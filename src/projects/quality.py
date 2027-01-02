"""Drafts reference immutable batch rows. One leased quality job runs at a time."""

import asyncio
import json
import logging
import secrets
import time
from collections import Counter, defaultdict
from typing import Literal

from fastapi import Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from psycopg.types.json import Jsonb

from . import datasets as ds
from .models import project

ROOT = ds.URL + "/{did}/drafts"
PATH = ROOT + "/{draft}"
RULES = "yolo-v2 / RGB-dHash64 ≤ 5"
BUSY = ("排队中", "检查中")
LABEL_FLAGS = {"类别无效", "检测框越界", "边界微量越界", "检测框格式错误", "重复框", "空标待确认"}


def setup(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS dataset_drafts(
            project_id bigint, id bigint GENERATED ALWAYS AS IDENTITY, dataset_id bigint NOT NULL,
            revision int NOT NULL DEFAULT 1, name text NOT NULL, actor text NOT NULL DEFAULT 'admin',
            created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(project_id,id),
            FOREIGN KEY(project_id,dataset_id) REFERENCES datasets);
        ALTER TABLE dataset_drafts ADD COLUMN IF NOT EXISTS cancelled_at timestamptz;
        CREATE UNIQUE INDEX IF NOT EXISTS active_draft_name ON dataset_drafts(project_id,dataset_id,name)
            WHERE cancelled_at IS NULL;
        ALTER TABLE dataset_drafts DROP CONSTRAINT IF EXISTS dataset_drafts_project_id_dataset_id_name_key;
        CREATE TABLE IF NOT EXISTS draft_batches(
            project_id bigint, draft_id bigint, batch_id bigint, added_revision int NOT NULL,
            PRIMARY KEY(project_id,draft_id,batch_id),
            FOREIGN KEY(project_id,draft_id) REFERENCES dataset_drafts,
            FOREIGN KEY(project_id,batch_id) REFERENCES data_batches);
        CREATE TABLE IF NOT EXISTS dataset_jobs(
            project_id bigint, id bigint GENERATED ALWAYS AS IDENTITY, draft_id bigint NOT NULL,
            revision int NOT NULL, project_revision int NOT NULL, input_hash text NOT NULL,
            rules text NOT NULL, class_version text NOT NULL, state text NOT NULL DEFAULT '排队中',
            total int NOT NULL, processed int NOT NULL DEFAULT 0, lease text, summary jsonb, error text,
            created_at timestamptz NOT NULL DEFAULT now(), heartbeat timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(project_id,id), FOREIGN KEY(project_id,draft_id) REFERENCES dataset_drafts);
        ALTER TABLE dataset_jobs ADD COLUMN IF NOT EXISTS mode text NOT NULL DEFAULT 'cpu';
        ALTER TABLE dataset_jobs ADD COLUMN IF NOT EXISTS full_scan boolean NOT NULL DEFAULT true;
        CREATE UNIQUE INDEX IF NOT EXISTS draft_active ON dataset_jobs(project_id,draft_id)
            WHERE state IN ('排队中','检查中');
        CREATE TABLE IF NOT EXISTS quality_rows(
            project_id bigint, job_id bigint, batch_id bigint, line int, issues jsonb NOT NULL,
            evidence jsonb NOT NULL, PRIMARY KEY(project_id,job_id,batch_id,line),
            FOREIGN KEY(project_id,job_id) REFERENCES dataset_jobs,
            FOREIGN KEY(project_id,batch_id) REFERENCES data_batches);
    """)


def draft_info(db, key, did, draft, *, read_only=False):
    row = db.execute(
        """SELECT * FROM dataset_drafts WHERE project_id=%s AND dataset_id=%s AND id=%s""", (key, did, draft)
    ).fetchone()
    if not row:
        raise HTTPException(404, "草稿不存在")
    if row["cancelled_at"] and not read_only:
        raise HTTPException(409, "草稿已取消")
    return row


def batches(db, p, dataset, draft, extra=()):
    rows = db.execute(
        """SELECT b.* FROM data_batches b WHERE b.project_id=%s AND b.dataset_id=%s
            AND (b.id=ANY(%s) OR b.id IN (SELECT batch_id FROM draft_batches WHERE project_id=%s AND draft_id=%s))
            ORDER BY b.id""",
        (p["id"], dataset["id"], list(extra), p["id"], draft),
    ).fetchall()
    if not rows or set(extra) - {b["id"] for b in rows}:
        raise HTTPException(422, "请选择同一数据集的批次")
    active = ds.bindings(db, p, dataset)[2]
    seen = set()
    for b in rows:
        g = active.get(b["source_id"])
        if not ds.visible(b, active) or g != b["permission"]:
            raise HTTPException(403, "批次授权已变化")
        if "snapshot" in g and (
            b["metadata"]["spec"] != ds.DIRECTORY
            or (g["task"] == "detect" and g["classes"] != dataset["classes"])
        ):
            raise HTTPException(409, "请更新整批索引或核实类别映射")
        pair = b["source_id"], b["external_id"]
        if pair in seen:
            raise HTTPException(409, "同一批次只能选择一个修订")
        seen.add(pair)
        b["total"] = sum(b["counts"].values()) - b["counts"]["问题"]
    return rows


def fingerprint(dataset, rows):
    return ds.digest(
        [
            RULES,
            dataset["class_version"],
            dataset["classes"],
            [(b["id"], b["digest"], b["permission"]) for b in rows],
        ]
    )


def latest(db, key, draft):
    return db.execute(
        "SELECT * FROM dataset_jobs WHERE project_id=%s AND draft_id=%s ORDER BY id DESC LIMIT 1", (key, draft)
    ).fetchone()


def require_idle(db, key, did, draft, version):
    if draft_info(db, key, did, draft)["revision"] != version:
        raise HTTPException(409, "草稿已变化")
    job = latest(db, key, draft)
    if job and job["state"] in BUSY:
        raise HTTPException(409, "请先取消检查或等待检查结束")


def compare(records, link=None):
    """Six disjoint bands guarantee a shared band for any distance at most five."""
    exact, buckets, refs, conflicts = {}, defaultdict(list), {}, {}
    comparisons = 0
    for rec in records:
        bid, line, ref, item = rec
        loc = [bid, line]

        def pair(other, kind, distance=None):
            previous = other[3]
            if link and kind == "近似帧":
                link((bid, line), (other[0], other[1]))
            item["issues"].setdefault(kind, [other[0], other[1]])
            previous["issues"].setdefault(kind, loc)
            if distance is not None:
                item.setdefault("distance", distance)
                previous.setdefault("distance", distance)

        if ref:
            if ref in refs:
                pair(refs[ref], "标注多重引用")
            refs.setdefault(ref, rec)
        if "pixel" not in item:
            continue
        other = exact.setdefault(item["pixel"], rec)
        if other is not rec:
            pair(other, "完全重复")
            if other[3].get("boxes") != item.get("boxes"):
                pair(other, "同图标注冲突")
                conflicts.setdefault(item["pixel"], loc)
            continue
        value = item["dhash"]
        bands = [(i, (value >> i) & 2047) for i in range(0, 64, 11)]
        checked = set()
        for band in bands:
            for candidate in buckets[band]:
                if id(candidate) in checked:
                    continue
                checked.add(id(candidate))
                comparisons += 1
                if comparisons > 5000000:
                    raise HTTPException(413, "相似检索超限，请缩小草稿")
                distance = (value ^ candidate[3]["dhash"]).bit_count()
                if distance <= 5:
                    pair(candidate, "近似帧", distance)
            buckets[band].append(rec)
    for _, _, _, item in records:
        pixel = item.get("pixel")
        if pixel in conflicts:
            item["issues"].setdefault("同图标注冲突", conflicts[pixel])
        if pixel and "近似帧" in exact[pixel][3]["issues"]:
            representative = exact[pixel][3]
            item["issues"]["近似帧"] = representative["issues"]["近似帧"]
            item["distance"] = representative["distance"]


def validate(db, job, lock=False):
    key = job["project_id"]
    p = project(db, key, write=lock)
    d = db.execute(
        "SELECT * FROM dataset_drafts WHERE project_id=%s AND id=%s", (key, job["draft_id"])
    ).fetchone()
    dataset = ds.dataset(db, key, d["dataset_id"])
    rows = batches(db, p, dataset, d["id"])
    if (
        d["cancelled_at"]
        or d["revision"] != job["revision"]
        or p["revision"] != job["project_revision"]
        or p["status"] == "已归档"
        or fingerprint(dataset, rows) != job["input_hash"]
    ):
        raise HTTPException(409, "草稿、规则或授权已变化")
    return p, dataset, rows


def prior_features(db, job, bid):
    if job["full_scan"]:
        return {}
    # Scope reuse to an immutable, currently authorized batch. Never reuse pair or permission decisions.
    previous = db.execute(
        """SELECT id, rules, class_version, summary->'details'->%s::text AS detail
           FROM dataset_jobs WHERE project_id=%s AND state='已完成' AND id<%s
           AND summary->'details'->%s::text->>'full'='true' ORDER BY id DESC LIMIT 1""",
        (str(bid), job["project_id"], job["id"], str(bid)),
    ).fetchone()
    if not previous:
        return {}
    info = previous["detail"]
    legacy = previous["rules"] == "yolo-v2 / RGB-dHash64 ≤ 5"
    images = info.get("image_rule", "rgb-v1" if legacy else None) == "rgb-v1"
    labels = (
        previous["class_version"] == job["class_version"]
        and info.get("label_rule", "decimal-v2" if legacy else None) == "decimal-v2"
    )
    cache = {}
    for row in db.execute(
        """SELECT line, evidence, issues FROM quality_rows
                        WHERE project_id=%s AND batch_id=%s AND job_id=%s""",
        (job["project_id"], bid, previous["id"]),
    ):
        e = row["evidence"]
        entry = {}
        if images and e.get("pixel"):
            entry.update({k: e[k] for k in ("image", "pixel", "size", "dhash")})
        if labels and "boxes" in e:
            entry.update(
                label=e["label"],
                boxes=e["boxes"],
                label_issues={k: v for k, v in row["issues"].items() if k in LABEL_FLAGS},
            )
        if entry:
            cache[str(row["line"])] = entry
    return {"pillow": info["pillow"], "rows": cache}


def run(db, job):
    start = time.monotonic()
    p, dataset, rows = validate(db, job)
    key = p["id"]
    identity = (key, job["id"], job["lease"])
    records, details = [], {}
    for b in rows:
        bid, m = b["id"], b["metadata"]
        inputs = db.execute(
            """SELECT line,source_key,payload->>'label_ref' AS label,
            payload->'issues' AS issues,payload->'image'->>'sha256' AS image_hash,
            payload->'label'->>'sha256' AS label_hash FROM data_batch_rows
            WHERE project_id=%s AND batch_id=%s""",
            (key, bid),
        ).fetchall()
        expected = {r["line"]: r for r in inputs}
        if len(expected) != b["total"]:
            raise HTTPException(409, "批次记录数不符")
        with ds.worker_response(
            "quality",
            p,
            body=prior_features(db, job, bid),
            mode=job["mode"],
            source_id=b["source_id"],
            dataset=dataset["code"],
            purpose=m["purpose"],
            manifest_id=m["manifest_id"],
            classes=len(dataset["classes"]),
            checksum=b["manifest_sha256"],
            grant_hash=ds.digest(b["permission"]),
        ) as stream:
            for line in stream:
                chunk = json.loads(line)
                if "error" in chunk:
                    raise HTTPException(409, chunk["error"])
                if "complete" in chunk:
                    if expected or chunk["complete"] != len(inputs):
                        raise HTTPException(409, "清单传输不完整")
                    details[str(bid)] = chunk
                    break
                for item in chunk["rows"]:
                    r = expected.pop(item["line"], None)
                    if not r or r["source_key"] != item.pop("key"):
                        raise HTTPException(409, "来源行已变化")
                    for issue in r["issues"]:
                        item["issues"].setdefault(issue, [])
                    for field, title in (("image", "图片"), ("label", "标注")):
                        if r[field + "_hash"] and item.get(field) != r[field + "_hash"]:
                            item["issues"][title + "内容变化"] = []
                    ref = (b["source_id"], r["label"]) if r["label"] else None
                    records.append((bid, r["line"], ref, item))
                if not db.execute(
                    """UPDATE dataset_jobs SET processed=%s,heartbeat=now()
                        WHERE project_id=%s AND id=%s AND lease=%s AND state='检查中'""",
                    (len(records), *identity),
                ).rowcount:
                    return
            else:
                raise HTTPException(503, "质检传输中断")
    scan_time = time.monotonic() - start
    compare(records)
    kinds = Counter(k for *_, item in records for k in item["issues"])
    full = sum(item["full"] for *_, item in records)
    summary = dict(
        scan_seconds=round(scan_time, 3),
        compare_seconds=round(time.monotonic() - start - scan_time, 3),
        gpu=sum(d["gpu"] for d in details.values()),
        deferred=sum(d["deferred"] for d in details.values()),
        image_hits=sum(d["image_hits"] for d in details.values()),
        label_hits=sum(d["label_hits"] for d in details.values()),
        kinds=dict(kinds),
        full=full,
        affected=sum(bool(r[3]["issues"]) for r in records),
        details=details,
        orphans=sum(len(d["orphans"]) for d in details.values()),
    )
    with db.transaction():
        validate(db, job, True)
        if not db.execute(
            """UPDATE dataset_jobs SET state='已完成',summary=%s,heartbeat=now()
                WHERE project_id=%s AND id=%s AND lease=%s AND state='检查中'""",
            (Jsonb(summary), *identity),
        ).rowcount:
            return
        with db.cursor().copy(
            "COPY quality_rows(project_id,job_id,batch_id,line,issues,evidence) FROM STDIN"
        ) as copy:
            for bid, line, _, item in records:
                issues = item.pop("issues")
                copy.write_row((key, job["id"], bid, line, Jsonb(issues), Jsonb(item)))
        db.execute(
            "UPDATE dataset_jobs SET heartbeat=clock_timestamp() WHERE project_id=%s AND id=%s",
            (key, job["id"]),
        )


def work(connect):
    with connect() as db:
        db.autocommit = True
        if not db.execute("SELECT pg_try_advisory_lock(78112012) AS ok").fetchone()["ok"]:
            return
        # Only the session holding the advisory lock can own a running job.
        db.execute("UPDATE dataset_jobs SET state='失联',heartbeat=now() WHERE state='检查中'")
        while True:
            job = db.execute(
                """UPDATE dataset_jobs SET state='检查中',lease=%s,heartbeat=now()
                WHERE id=(SELECT id FROM dataset_jobs WHERE state='排队中' ORDER BY id
                          LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING *""",
                (secrets.token_hex(16),),
            ).fetchone()
            if not job:
                return
            try:
                run(db, job)
            except Exception as exc:
                logging.error("Quality job %d failed (%s)", job["id"], type(exc).__name__)
                db.execute(
                    """UPDATE dataset_jobs SET state='失败',error=%s,heartbeat=now()
                    WHERE project_id=%s AND id=%s AND lease=%s AND state='检查中'""",
                    (
                        exc.detail if isinstance(exc, HTTPException) else "质检执行失败",
                        job["project_id"],
                        job["id"],
                        job["lease"],
                    ),
                )


async def dispatch(connect, wake):
    while True:
        wake.clear()
        try:
            await asyncio.to_thread(work, connect)
        except Exception:
            logging.error("Quality queue unavailable")
        try:
            await asyncio.wait_for(wake.wait(), 30)
        except TimeoutError:
            pass


def register(app, connect, render, check_token):
    def back(key, did, draft):
        return RedirectResponse(PATH.format(key=key, did=did, draft=draft), 303)

    @app.post(ROOT)
    @app.post(PATH + "/members")
    def edit(
        key: int,
        did: int,
        token: str = Form(),
        revision: int = Form(),
        batch: list[int] = Form(),
        name: str = Form(""),
        draft: int = 0,
        version: int = 0,
    ):
        check_token(token)
        name = name.strip()
        with connect() as db:
            p = ds.checked(db, key, ds.Identity(token=token, revision=revision))
            dataset = ds.dataset(db, key, did)
            batches(db, p, dataset, draft, batch)
            if dataset["task"] != "detect" or not dataset["classes"]:
                raise HTTPException(422, "需要已登记类别的检测数据集")
            if not draft:
                if not name:
                    name = "批次 " + "、".join(map(str, sorted(set(batch))))
                if len(name) > 80 or not name.isprintable():
                    raise HTTPException(422, "草稿名称无效")
                new = db.execute(
                    """INSERT INTO dataset_drafts(project_id,dataset_id,name) VALUES(%s,%s,%s)
                    ON CONFLICT DO NOTHING RETURNING id""",
                    (key, did, name),
                ).fetchone()
                if not new:
                    raise HTTPException(409, "同名草稿已存在")
                draft, version = new["id"], 1
            else:
                require_idle(db, key, did, draft, version)
                version += 1
            inserted = db.execute(
                """INSERT INTO draft_batches(project_id,draft_id,batch_id,added_revision)
                SELECT %s,%s,unnest(%s::bigint[]),%s ON CONFLICT DO NOTHING""",
                (key, draft, batch, version),
            ).rowcount
            if not inserted:
                raise HTTPException(409, "所选批次已在草稿中")
            db.execute(
                "UPDATE dataset_drafts SET revision=%s WHERE project_id=%s AND id=%s", (version, key, draft)
            )
        return back(key, did, draft)

    @app.post(PATH + "/discard")
    def discard(
        key: int, did: int, draft: int, token: str = Form(), revision: int = Form(), version: int = Form()
    ):
        check_token(token)
        with connect() as db:
            p = ds.checked(db, key, ds.Identity(token=token, revision=revision))
            require_idle(db, key, did, draft, version)
            batches(db, p, ds.dataset(db, key, did), draft)
            db.execute(
                "UPDATE dataset_drafts SET cancelled_at=now() WHERE project_id=%s AND id=%s",
                (key, draft),
            )
        return RedirectResponse(ds.URL.format(key=key) + "#quality", 303)

    @app.post(PATH + "/check")
    def check(
        key: int,
        did: int,
        draft: int,
        token: str = Form(),
        revision: int = Form(),
        version: int = Form(),
        previous: int = Form(),
        mode: Literal["auto", "cpu", "gpu"] = Form("auto"),
        full_scan: bool = Form(False),
    ):
        check_token(token)
        with connect() as db:
            p = ds.checked(db, key, ds.Identity(token=token, revision=revision))
            dataset = ds.dataset(db, key, did)
            d = draft_info(db, key, did, draft)
            if d["revision"] != version:
                raise HTTPException(409, "草稿已变化")
            rows = batches(db, p, dataset, draft)
            job = latest(db, key, draft)
            if job and (job["state"] in BUSY or job["id"] != previous):
                return back(key, did, draft)
            total = sum(b["total"] for b in rows)
            if total > 100000:
                raise HTTPException(413, "单次质检上限 100000 行")
            db.execute(
                """INSERT INTO dataset_jobs(project_id,draft_id,revision,project_revision,
                input_hash,rules,class_version,total,mode,full_scan) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    key,
                    draft,
                    version,
                    revision,
                    fingerprint(dataset, rows),
                    RULES,
                    dataset["class_version"],
                    total,
                    mode,
                    full_scan,
                ),
            )
        app.state.quality_loop.call_soon_threadsafe(app.state.quality_wake.set)
        return back(key, did, draft)

    @app.post(PATH + "/cancel")
    def cancel(
        key: int,
        did: int,
        draft: int,
        token: str = Form(),
        revision: int = Form(),
        version: int = Form(),
        job_id: int = Form(),
    ):
        check_token(token)
        with connect() as db:
            p = ds.checked(db, key, ds.Identity(token=token, revision=revision))
            draft_info(db, key, did, draft)
            batches(db, p, ds.dataset(db, key, did), draft)
            if not db.execute(
                """UPDATE dataset_jobs SET state='已取消',heartbeat=now()
                WHERE project_id=%s AND draft_id=%s AND revision=%s AND id=%s AND state IN ('排队中','检查中')""",
                (key, draft, version, job_id),
            ).rowcount:
                raise HTTPException(409, "任务已结束")
        return back(key, did, draft)

    @app.get(PATH)
    def detail(
        request: Request, key: int, did: int, draft: int, page: int = 1, kind: str = "", report: int = 0
    ):
        with connect() as db:
            p = project(db, key)
            dataset = ds.dataset(db, key, did)
            d = draft_info(db, key, did, draft, read_only=True)
            rows = batches(db, p, dataset, draft)
            jobs = db.execute(
                """SELECT id,revision,state,created_at FROM dataset_jobs
                WHERE project_id=%s AND draft_id=%s ORDER BY id DESC""",
                (key, draft),
            ).fetchall()
            last = jobs[0] if jobs else None
            job = None
            if report or (last and last["revision"] == d["revision"]):
                job = db.execute(
                    """SELECT * FROM dataset_jobs WHERE project_id=%s AND draft_id=%s AND id=%s""",
                    (key, draft, report or last["id"]),
                ).fetchone()
                if not job:
                    raise HTTPException(404, "报告不存在")
            findings, paging = [], {}
            if job and job["state"] == "已完成":
                summary = job["summary"]
                total = summary["kinds"].get(kind, 0) if kind else summary["affected"]
                paging = ds.pages(total, page)
                paging["last_page"] = paging.pop("last")
                findings = db.execute(
                    """SELECT q.batch_id,q.line,q.issues,q.evidence->'distance' AS distance,
                        r.payload->>'image_ref' AS image,r.payload->>'label_ref' AS label
                    FROM quality_rows q JOIN data_batch_rows r USING(project_id,batch_id,line)
                    WHERE q.project_id=%s AND q.job_id=%s AND q.issues <> '{}' AND (%s='' OR q.issues ? %s)
                    ORDER BY q.batch_id,q.line LIMIT %s OFFSET %s""",
                    (key, job["id"], kind, kind, ds.PAGE_SIZE, (page - 1) * ds.PAGE_SIZE),
                ).fetchall()
        result = render(
            request,
            "quality",
            p=p,
            ds=dataset,
            d=d,
            batches=rows,
            job=job,
            last=last,
            jobs=jobs,
            busy=bool(job and job["state"] in BUSY),
            findings=findings,
            kind=kind,
            report=report,
            **paging,
        )
        if job and job["state"] in BUSY:
            result.headers["Refresh"] = "3"
        return result
