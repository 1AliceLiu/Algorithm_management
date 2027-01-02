"""Project-specific split drafts. Original batches and test membership are immutable."""

import hmac
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import PurePosixPath
from urllib.parse import urlencode

from fastapi import Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from psycopg.types.json import Jsonb

from . import datasets as ds, quality
from .models import project

URL = ds.URL + "/{did}/batches/{bid}/split"
PARTS = {"train": "训练集", "val": "验证集", "test": "测试集", "hold": "待复核"}
# Extra grouping dimension and maximum continuous capture gap in seconds.
PROFILES = {
    "helmet": ("安全帽 · 独立方案与报警时段", "", 300),
    "huawei": ("车辆 · 点位与视频段", "camera_id", 0),
    "smoke": ("吸烟 · 连续行为事件", "", 120),
    "fire_smoke_detection": ("火灾烟雾 · 同场景事件", "scene", 600),
    "HK-plate-recognition": ("车牌 · 原图与过车序列", "", 30),
    "harness_detection": ("安全带 · 作业场景与人员裁剪", "scene", 300),
    "harness": ("安全带 · 原始人员帧", "", 180),
    "ppeVest": ("反光衣 · 原图与增强族", "", 60),
    "life_jacket": ("救生衣 · 机位连续时段", "", 300),
    "VideoInspector": ("监控 · 独立机位", "camera_id", 0),
}
VARIANTS = ("B", "C", "D")


def setup(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS split_versions(
          project_id bigint, target bigint, variant text, version int, source_id text NOT NULL,
          batch_id bigint, plan jsonb NOT NULL, input_digest text NOT NULL, summary jsonb NOT NULL,
          created_at timestamptz NOT NULL DEFAULT now(), actor text NOT NULL DEFAULT 'admin',
          PRIMARY KEY(project_id,target,variant,version),
          FOREIGN KEY(project_id,target) REFERENCES data_batches,
          FOREIGN KEY(project_id,batch_id) REFERENCES data_batches,
          FOREIGN KEY(project_id,source_id) REFERENCES dataset_sources);
        CREATE TABLE IF NOT EXISTS split_members(
          project_id bigint, target bigint, variant text, version int, line int,
          part text NOT NULL CHECK(part IN ('train','val','test','hold')),
          group_id text NOT NULL, reason text NOT NULL, metadata jsonb NOT NULL,
          PRIMARY KEY(project_id,target,variant,version,line),
          FOREIGN KEY(project_id,target,variant,version) REFERENCES split_versions);
    """)


def variants(code, folder):
    return (
        VARIANTS
        if code == "helmet" and folder == "data/helm_finetune_dataset-20261221"
        else ("",)
    )


def original(ref, variant):
    parts = ref.split("/")
    if variant:
        if ref.startswith("common_test/images/"):
            return "test"
        if not ref.startswith((variant + "/train/images/", variant + "/val/images/")):
            return None
    return next(
        (
            "val" if s == "valid" else s
            for s in parts[:-1]
            if s in ("train", "val", "valid", "test")
        ),
        "",
    )


def allocate(code, plan, previous, incoming, child):
    """Connect hard relations first. Keep old assignments fixed even across revisions."""
    rows = previous + incoming
    parent = list(range(len(rows)))
    seen, moments, features = {}, defaultdict(list), []
    duplicates = set()
    prior_names = {PurePosixPath(r["image_ref"]).name.casefold() for r in previous}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    def bind(i, key, exact=False):
        j = seen.setdefault(key, i)
        if j != i:
            union(i, j)
            if exact:
                duplicates.add(i)

    for i, row in enumerate(rows):
        source = row["source_id"]
        ref = row["image_ref"]
        stem = PurePosixPath(ref).stem
        if i >= len(previous) and PurePosixPath(ref).name.casefold() in prior_names:
            row.setdefault("block", "与历史图片同名")
        for field in ("pixel", "image_hash"):
            if row.get(field):
                bind(i, (field, row[field]), True)
        bind(i, ("key", source, row["source_key"]), True)
        bind(i, ("family", source, row["source_key"]))
        if row.get("parent_key"):
            bind(i, ("family", source, row["parent_key"]))
        for field in ("video_id", "event_id", plan["extra"]):
            if row.get(field):
                bind(i, (field, source if field == "video_id" else code, row[field]))
        if code == "huawei":
            camera = re.search(r"(?:^|_)((?:dahua|cam)\d+)", stem, re.I)
            stream = re.split(r"_frame_|_f\d+$", stem)
            if camera or len(stream) > 1:
                bind(i, ("point", (camera[1] if camera else stream[0]).lower()))
        if code in ("ppeVest", "harness", "harness_detection", "HK-plate-recognition"):
            family = re.split(
                r"[_-](?:aug|crop|flip|plate)\d*(?:[_.-]|$)", stem, flags=re.I
            )[0]
            if family:
                bind(i, ("original", family))
        if plan["gap"]:
            match = re.fullmatch(r"cam(\d+)_(\d{8})_(\d{6})_\d+", stem, re.I)
            jacket = (
                re.match(r"(\d{4})_(\d{8})T(\d{6})\d+Z_", stem)
                if code == "life_jacket"
                else None
            )
            try:
                if row.get("camera_id") and row.get("captured_at"):
                    dt = datetime.fromisoformat(row["captured_at"])
                    if dt.tzinfo:
                        moments[("record", row["camera_id"])].append(
                            (dt.timestamp(), i)
                        )
                elif match or jacket:
                    cam, day, clock = (match or jacket).groups()
                    dt = datetime.strptime(day + clock, "%Y%m%d%H%M%S")
                    moments[("hint", cam)].append(
                        ((dt - datetime(1970, 1, 1)).total_seconds(), i)
                    )
            except (ValueError, OverflowError):
                pass
        if row.get("pixel") and row.get("dhash") is not None:
            features.append(
                (
                    0,
                    i,
                    None,
                    dict(
                        pixel=row["pixel"],
                        dhash=row["dhash"],
                        boxes=row.get("boxes"),
                        issues={},
                    ),
                )
            )
    for sequence in moments.values():
        sequence.sort()
        for (a, i), (b, j) in zip(sequence, sequence[1:]):
            if b - a <= plan["gap"]:
                union(i, j)
    # Near matches are candidates only. Keep them out of automatic cross-set assignments.
    quality.compare(features, lambda a, b: union(a[1], b[1]))
    for _, i, _, evidence in features:
        if "同图标注冲突" in evidence["issues"]:
            rows[i]["block"] = "同图标注冲突"
        if "近似帧" in evidence["issues"]:
            rows[i]["near"] = True

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    ratios = plan["append"] if child else plan["base"]
    counts = Counter()
    free = []
    for members in groups.values():
        old = [rows[i] for i in members if i < len(previous)]
        new = [i for i in members if i >= len(previous)]
        if not new:
            continue
        fixed = {r["part"] for r in old}
        fixed.update(rows[i]["lock"] for i in new if rows[i].get("lock"))
        group = (
            old[0]["group_id"]
            if old
            else ds.digest(
                sorted((rows[i]["source_id"], rows[i]["source_key"]) for i in members)
            )
        )
        available = []
        for i in new:
            r = rows[i]
            r["group_id"] = group
            if not child and r.get("lock"):
                part, reason = r["lock"], "原始划分"
                if len(fixed) > 1 or i in duplicates or r.get("block"):
                    r["risk"] = r.get("block") or (
                        "跨集合关联" if len(fixed) > 1 else "完全重复"
                    )
                    reason += " · " + r["risk"]
            elif r.get("block"):
                part, reason = "hold", r["block"]
            elif child and "test" in fixed:
                part, reason = "hold", "测试集保护"
            elif len(fixed) > 1 or "hold" in fixed:
                part, reason = "hold", "关联组冲突"
            elif i in duplicates:
                part, reason = "hold", "完全重复"
            elif fixed:
                part, reason = next(iter(fixed)), "继承关联组"
            else:
                available.append(i)
                continue
            r.update(part=part, reason=reason)
            counts[part] += 1
        if available:
            free.append((group, available))
    total = len(incoming) - counts["hold"]
    for group, members in sorted(
        free, key=lambda x: (-len(x[1]), ds.digest([plan["seed"], x[0]]))
    ):
        part = max(
            (k for k in ratios if ratios[k]),
            key=lambda k: (ratios[k] * total - 100 * counts[k], k),
        )
        for i in members:
            rows[i].update(part=part, reason="按组分配")
        counts[part] += len(members)
    return counts


class Choice(ds.Identity):
    variant: str = ""
    head: int = 0
    source: str = ""
    val: int = 10
    test: int = 10
    child_val: int = 20
    mapping: str = ""
    signature: str = ""
    expires: int = 0


def read_batch(db, key, b, variant):
    data = db.execute(
        """SELECT r.line,r.source_key,r.payload,q.evidence,q.issues
        FROM data_batch_rows r LEFT JOIN quality_rows q ON q.project_id=r.project_id
        AND q.batch_id=r.batch_id AND q.line=r.line AND q.job_id=(
            SELECT max(j.id) FROM dataset_jobs j JOIN draft_batches m ON
            (j.project_id,j.draft_id)=(m.project_id,m.draft_id)
            WHERE j.project_id=%s AND m.batch_id=%s AND j.state='已完成'
            AND j.revision>=m.added_revision AND j.rules=%s)
        WHERE r.project_id=%s AND r.batch_id=%s ORDER BY r.line""",
        (key, b["id"], quality.RULES, key, b["id"]),
    ).fetchall()
    rows = []
    if len(data) != sum(b["counts"].values()) - b["counts"]["问题"]:
        raise HTTPException(409, "批次行数已变化")
    for r in data:
        p = r["payload"]
        ref = p.get("image_ref", "")
        hint = original(ref, variant)
        if hint is None:
            continue
        declared = p.get("requested_split")
        e = r["evidence"] or {}
        item = {
            k: p[k]
            for k in (
                "video_id",
                "event_id",
                "parent_key",
                "camera_id",
                "captured_at",
                "scene",
            )
            if p.get(k)
        }
        item.update(
            line=r["line"],
            source_key=r["source_key"],
            image_ref=ref,
            label_ref=p.get("label_ref", ""),
            image_hash=e.get("image") or (p.get("image") or {}).get("sha256"),
            pixel=e.get("pixel"),
            dhash=e.get("dhash"),
            boxes=e.get("boxes"),
        )
        lock = declared or hint
        if declared and hint and declared != hint:
            item["block"] = "原划分冲突"
        if lock:
            item["lock"] = lock
        if p.get("issues") or p.get("quarantine") and "snapshot" not in b["permission"]:
            item["block"] = "来源异常或隔离"
        issues = set(r["issues"] or {}) - {"近似帧", "完全重复"}
        if issues:
            item["block"] = "、".join(sorted(issues))
        rows.append(item)
    return rows


def context(db, p, did, bid, variant):
    key = p["id"]
    dataset = ds.dataset(db, key, did)
    if dataset["task"] not in ("detect", "classify"):
        raise HTTPException(422, "请先核实目标数据集类别")
    active = ds.bindings(db, p, dataset)[2]
    candidates = db.execute(
        "SELECT * FROM data_batches WHERE project_id=%s AND dataset_id=%s ORDER BY id DESC",
        (key, did),
    ).fetchall()
    batches = {
        b["id"]: b
        for b in candidates
        if ds.visible(b, active) and active[b["source_id"]] == b["permission"]
    }
    if bid not in batches:
        raise HTTPException(403, "目标批次未授权")
    b = batches[bid]
    choices = variants(p["code"], b["permission"].get("folder"))
    variant = variant or choices[-1]
    if variant not in choices:
        raise HTTPException(422, "划分方案无效")
    scope = (key, bid, variant)
    history = db.execute(
        """SELECT * FROM split_versions WHERE project_id=%s AND target=%s
                           AND variant=%s ORDER BY version DESC""",
        scope,
    ).fetchall()
    used = {v["source_id"] for v in history} | {b["source_id"]}
    used_ids = {v["batch_id"] for v in history} | {bid}
    used_batches = {
        (v["source_id"], v["external_id"]) for i, v in batches.items() if i in used_ids
    }
    directories = {v["source_id"] for v in history if not v["batch_id"]}
    options = {
        "batch-" + str(i): (
            "批次 " + str(i) + " · " + v["permission"].get("folder", v["source_id"])
        )
        for i, v in batches.items()
        if v["source_id"] not in directories
        and (v["source_id"], v["external_id"]) not in used_batches
    }
    mounted = ds.worker("subset-sources", p)
    live = {}
    if mounted:
        grants = ds.worker("sources", p)
        registered = db.execute(
            "SELECT source_id,permission FROM dataset_sources WHERE project_id=%s",
            (key,),
        )
        registered = {r["source_id"]: r["permission"] for r in registered}
        for g in grants:
            sid = g["source_id"]
            if (
                sid in mounted
                and registered.get(sid) == g
                and g.get("project_code") == p["code"]
                and (
                    g["dataset"] == dataset["code"]
                    or (
                        p["code"] == "helmet"
                        and g["folder"] == "data/hard-sample"
                        and dataset["classes"] == ["head", "helmet"]
                    )
                )
            ):
                live[sid] = g
                if sid not in used:
                    options["dir-" + sid] = "服务器目录 · " + g["folder"]
    for v in history:
        grant = (
            batches.get(v["batch_id"], {}).get("permission")
            if v["batch_id"]
            else live.get(v["source_id"])
        )
        if not grant or ds.digest(grant) != v["summary"]["permission"]:
            raise HTTPException(403, "划分来源授权已变化")
    return dict(
        p=p,
        ds=dataset,
        base=b,
        scope=scope,
        variant=variant,
        choices=choices,
        history=history,
        options=options,
        live=live,
        batches=batches,
        profile=PROFILES.get(p["code"], ("来源视频与事件", "", 0)),
    )


def members(db, ctx, version):
    return [
        r["metadata"]
        for r in db.execute(
            """SELECT metadata FROM split_members
        WHERE project_id=%s AND target=%s AND variant=%s AND version<=%s ORDER BY version,line""",
            (*ctx["scope"], version),
        )
    ]


def preview(db, ctx, form):
    history, p, dataset = ctx["history"], ctx["p"], ctx["ds"]
    if form.head != (history[0]["version"] if history else 0):
        raise HTTPException(409, "计划已更新，请刷新")
    if history:
        plan = history[0]["plan"]
        if form.source not in ctx["options"]:
            raise HTTPException(409, "子集已加入或来源不可用")
        if (
            plan["project"] != p["code"]
            or plan["classes"] != dataset["classes"]
            or plan["class_version"] != dataset["class_version"]
        ):
            raise HTTPException(409, "项目或类别已变化")
    else:
        if form.source or not (
            0 < form.val < 100
            and 0 <= form.test < 100 - form.val
            and 0 < form.child_val < 100
        ):
            raise HTTPException(422, "请核对训练、验证及测试比例")
        title, extra, gap = ctx["profile"]
        plan = dict(
            project=p["code"],
            classes=dataset["classes"],
            class_version=dataset["class_version"],
            title=title,
            extra=extra,
            gap=gap,
            seed=42,
            rule=1,
            base=dict(train=100 - form.val - form.test, val=form.val, test=form.test),
            append=dict(train=100 - form.child_val, val=form.child_val, test=0),
        )
    old = members(db, ctx, form.head)
    mapping = ""
    if form.source.startswith("dir-"):
        sid = form.source[4:]
        grant = ctx["live"][sid]
        mapping = ",".join(dataset["classes"])
        if not mapping or form.mapping != mapping:
            raise HTTPException(422, "请确认子集类别编号与目标顺序一致")
        scan = ds.worker("subset", p, source_id=sid)
        if scan["grant"] != grant:
            raise HTTPException(409, "来源已更新")
        incoming, stamp, bid = scan["rows"], scan["stamp"], None
        for row in incoming:
            if hint := original(row["image_ref"], ""):
                row["lock"] = hint
    else:
        b = ctx["batches"][int(form.source[6:])] if history else ctx["base"]
        grant, stamp, bid = b["permission"], b["digest"], b["id"]
        sid = b["source_id"]
        if history and len(variants(p["code"], grant.get("folder"))) > 1:
            raise HTTPException(422, "多个独立方案不能作为单个子集")
        incoming = read_batch(db, p["id"], b, "" if history else ctx["variant"])
    if not incoming or len(old) + len(incoming) > 100000:
        raise HTTPException(413, "范围为空或超过 100000 行")
    for row in incoming:
        row.update(source_id=sid, version=form.head + 1)
        if dataset["task"] == "detect" and not row.get("label_ref"):
            row["block"] = "缺少标注"
    added = allocate(p["code"], plan, old, incoming, bool(history))
    summary = dict(
        before=Counter(r["part"] for r in old),
        added=dict(added),
        permission=ds.digest(grant),
        stamp=stamp,
        folder=grant.get("folder", sid),
        mapping=mapping,
        index_only=sum(not r.get("pixel") for r in incoming),
        risks=sum(bool(r.get("risk")) for r in incoming),
        near=sum(bool(r.get("near")) for r in incoming),
    )
    fingerprint = ds.digest(
        [ctx["scope"], p["revision"], form.head, bid, plan, summary, incoming]
    )
    return dict(
        plan=plan,
        summary=summary,
        rows=old + incoming,
        incoming=incoming,
        fingerprint=fingerprint,
        sid=sid,
        batch_id=bid,
    )


def register(app, connect, render, check_token, secret):
    def sign(value, expires):
        return hmac.digest(secret, f"split:{value}:{expires}".encode(), "sha256").hex()

    @app.get(URL)
    def show(
        request: Request,
        key: int,
        did: int,
        bid: int,
        variant: str = "",
        version: int = 0,
        part: str = "",
        page: int = 1,
    ):
        with connect() as db:
            ctx = context(db, project(db, key), did, bid, variant)
            history = ctx["history"]
            selected = (
                next((h for h in history if h["version"] == version), None)
                if version
                else (history[0] if history else None)
            )
            if version and not selected:
                raise HTTPException(404, "找不到该划分版本")
            rows = members(db, ctx, selected["version"]) if selected else []
            if part:
                rows = [r for r in rows if r["part"] == part]
            paging = ds.pages(len(rows), page)
            return render(
                request,
                "splits",
                **ctx,
                selected=selected,
                parts=PARTS,
                part=part,
                rows=rows[(page - 1) * ds.PAGE_SIZE : page * ds.PAGE_SIZE],
                **paging,
            )

    @app.post(URL)
    def split(request: Request, key: int, did: int, bid: int, form: Choice = Form()):
        check_token(form.token)
        with connect() as db:
            p = ds.checked(db, key, form, lock=bool(form.signature))
            ctx = context(db, p, did, bid, form.variant)
            result = preview(db, ctx, form)
            scope = ctx["scope"]
            if not form.signature:
                expires = int(time.time()) + 600
                return render(
                    request,
                    "splits",
                    **ctx,
                    parts=PARTS,
                    selected=result,
                    rows=result["incoming"][: ds.PAGE_SIZE],
                    pending=True,
                    expires=expires,
                    signature=sign(result["fingerprint"], expires),
                    fields=form.model_dump(exclude={"token", "expires", "signature"}),
                )
            if form.expires <= time.time() or not hmac.compare_digest(
                form.signature.encode(),
                sign(result["fingerprint"], form.expires).encode(),
            ):
                raise HTTPException(409, "文件或计划已变化，请重新预览")
            version = form.head + 1
            db.execute(
                """INSERT INTO split_versions(project_id,target,variant,version,source_id,batch_id,
                plan,input_digest,summary) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    *scope,
                    version,
                    result["sid"],
                    result["batch_id"],
                    Jsonb(result["plan"]),
                    result["fingerprint"],
                    Jsonb(result["summary"]),
                ),
            )
            with db.cursor().copy(
                "COPY split_members(project_id,target,variant,version,line,part,group_id,reason,metadata) FROM STDIN"
            ) as copy:
                for r in result["incoming"]:
                    copy.write_row(
                        (
                            *scope,
                            version,
                            r["line"],
                            r["part"],
                            r["group_id"],
                            r["reason"],
                            Jsonb(r),
                        )
                    )
        return RedirectResponse(
            URL.format(key=key, did=did, bid=bid)
            + "?"
            + urlencode({"variant": ctx["variant"]}),
            303,
        )
