"""Project-scoped offline batch registration and import."""
import hashlib
import hmac
import json
import time
from collections import Counter
from contextlib import contextmanager
from http.client import HTTPException as ProtocolError
from typing import Annotated, Literal
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from fastapi import Form, HTTPException, Request
from fastapi.responses import RedirectResponse, StreamingResponse
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .models import project

URL = "/projects/{key}/datasets"
PAGE_SIZE = 100
DIRECTORY = "inventory-v2"
Code = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")]
Text = Annotated[str, Field(min_length=1, max_length=160, pattern=r"^[^\x00-\x1f]+$")]


def setup(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS datasets(
            project_id bigint REFERENCES projects, id bigint GENERATED ALWAYS AS IDENTITY,
            code text NOT NULL, task text NOT NULL DEFAULT 'detect', owner text NOT NULL,
            classes jsonb NOT NULL, class_version text NOT NULL, negative_policy text NOT NULL,
            PRIMARY KEY(project_id,id), UNIQUE(project_id,code));
        CREATE TABLE IF NOT EXISTS dataset_sources(
            project_id bigint, dataset_id bigint NOT NULL, source_id text,
            permission jsonb NOT NULL, registered_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(project_id,source_id), UNIQUE(project_id,dataset_id,source_id),
            FOREIGN KEY(project_id,dataset_id) REFERENCES datasets);
        CREATE TABLE IF NOT EXISTS data_batches(
            project_id bigint, id bigint GENERATED ALWAYS AS IDENTITY,
            dataset_id bigint NOT NULL, source_id text NOT NULL, external_id text NOT NULL,
            revision integer NOT NULL, metadata jsonb NOT NULL, permission jsonb NOT NULL,
            manifest_sha256 text NOT NULL, digest text NOT NULL, counts jsonb NOT NULL,
            actor text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY(project_id,id), UNIQUE(project_id,source_id,external_id,revision),
            FOREIGN KEY(project_id,dataset_id,source_id) REFERENCES dataset_sources(project_id,dataset_id,source_id));
        CREATE TABLE IF NOT EXISTS data_samples(
            project_id bigint, source_id text, source_key text,
            PRIMARY KEY(project_id,source_id,source_key),
            FOREIGN KEY(project_id,source_id) REFERENCES dataset_sources);
        CREATE TABLE IF NOT EXISTS sample_revisions(
            project_id bigint, source_id text, source_key text, revision integer,
            digest text NOT NULL, payload jsonb NOT NULL,
            PRIMARY KEY(project_id,source_id,source_key,revision),
            FOREIGN KEY(project_id,source_id,source_key) REFERENCES data_samples);
        CREATE TABLE IF NOT EXISTS data_batch_rows(
            project_id bigint, batch_id bigint, line integer, source_id text NOT NULL,
            source_key text NOT NULL, sample_revision integer, outcome text NOT NULL, payload jsonb NOT NULL,
            PRIMARY KEY(project_id,batch_id,line),
            FOREIGN KEY(project_id,batch_id) REFERENCES data_batches,
            FOREIGN KEY(project_id,source_id,source_key,sample_revision) REFERENCES sample_revisions);
    """)


class Identity(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    token: str
    revision: int


class Dataset(Identity):
    code: Code
    owner: Text
    classes: str = Field(max_length=4096)
    class_version: Code
    negative_policy: Literal["人工确认", "禁止负样本"]


class Registration(Identity):
    source_id: Code
    approval: str


class Batch(Identity):
    source_id: Code
    manifest_id: Code
    external_id: Code | None = None
    purpose: Text
    sampling: Text
    spec: Code
    start: AwareDatetime
    end: AwareDatetime


class Preview(Batch):
    page: int = Field(default=1, ge=1)


class Confirmation(Batch):
    expires: int
    head: int
    signature: str
    confirm_change: str = ""


@contextmanager
def worker_response(action, p, *, body=None, **params):
    query = urlencode(dict(project_id=p["id"], revision=p["revision"], **params))
    try:
        target = f"http://dataset-worker:8000/{action}?{query}"
        if body is not None:
            from urllib.request import Request as WorkerRequest
            target = WorkerRequest(target, data=json.dumps(body, separators=(",", ":")).encode(),
                                   headers={"Content-Type": "application/json"})
        with urlopen(target, timeout=45) as response:
            yield response
    except HTTPError as e:
        if e.code in (403, 409, 413, 422):
            raise HTTPException(e.code, json.load(e)["detail"])
        raise HTTPException(503, "采集端不可用")
    except (OSError, ValueError, ProtocolError):
        raise HTTPException(503, "采集端不可用")


def worker(action, p, **params):
    with worker_response(action, p, **params) as response:
        return json.load(response)


def directory_rows(p, grant, page=0):
    expected = sorted(grant["manifests"].items())
    count = processed = 0
    with worker_response("directory", p, dataset=grant["dataset"], source_id=grant["source_id"],
                         purpose="目录盘点", offset=max(0, page-1)*PAGE_SIZE,
                         limit=PAGE_SIZE if page else 0) as stream:
        for line in stream:
            part = json.loads(line)
            if "error" in part:
                raise HTTPException(part["status"], part["error"])
            if "complete" in part:
                if count == len(expected) and processed == part["complete"] == grant["count"]:
                    return
                break
            if count >= len(expected) or (part["part"], part["sha256"]) != expected[count]:
                raise HTTPException(409, "目录清单已变化，请重新预览")
            count += 1
            if not page and processed + len(part["rows"]) != part["processed"]:
                break
            processed = part["processed"]
            yield part["rows"]
    raise HTTPException(503, "目录传输不完整，请重试")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def checked(db, key, form, lock=True):
    p = project(db, key, write=lock)
    if p["status"] == "已归档" or p["revision"] != form.revision:
        raise HTTPException(409, "项目状态已变化，请刷新")
    return p


def dataset(db, key, did):
    item = db.execute("SELECT * FROM datasets WHERE project_id=%s AND id=%s", (key, did)).fetchone()
    if not item:
        raise HTTPException(404, "数据集不存在")
    return item


def bindings(db, p, ds, permissions=None):
    rows = db.execute("SELECT source_id,permission FROM dataset_sources WHERE project_id=%s AND dataset_id=%s",
                      (p["id"], ds["id"]))
    bound = {r["source_id"]: r["permission"] for r in rows}
    if permissions is None:
        permissions = worker("sources", p)
    grants = {g["source_id"]: g for g in permissions if g["dataset"] == ds["code"]
              and g.get("project_code", p["code"]) == p["code"]
              and (g["revision"] == p["revision"] or bound.get(g["source_id"]) == g)}
    active = {s: g for s, g in grants.items() if bound.get(s) == g}
    return bound, grants, active


def visible(batch, active):
    g = active.get(batch["source_id"])
    m = batch["metadata"]
    if g and "snapshot" in g and m["spec"] == DIRECTORY:
        return (m["purpose"] in g["purposes"] and batch["manifest_sha256"] == digest(g["manifests"])
                and batch["counts"].get("隔离") == g["count"])
    return (g and m["purpose"] in g["purposes"] and m["manifest_id"] in g["manifests"]
            and g["manifests"][m["manifest_id"]] in (None, batch["manifest_sha256"])
            and (g["history_checked"] or batch["counts"].get("隔离")))


def batch_rows(db, key, bid, page=None):
    return [r["payload"] for r in db.execute(
        """SELECT payload FROM data_batch_rows WHERE project_id=%s AND batch_id=%s
           ORDER BY line LIMIT %s OFFSET %s""", (key, bid, PAGE_SIZE if page else None, ((page or 1) - 1) * PAGE_SIZE))]


def pages(total, page):
    last = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    if not 1 <= page <= last:
        raise HTTPException(404, "页码无效")
    return dict(total=total, page=page, last=last)


def classify(db, key, source, rows, spec):
    latest = db.execute("""SELECT DISTINCT ON (source_key) * FROM sample_revisions
        WHERE project_id=%s AND source_id=%s AND source_key=ANY(%s)
        ORDER BY source_key,revision DESC""", (key, source, [r["source_key"] for r in rows]))
    current = {r["source_key"]: r for r in latest}
    for r in rows:
        if r.get("quarantine") or r["issues"]:
            r["outcome"] = "隔离" if r.get("quarantine") else "异常"
            continue
        content = {k: v for k, v in r.items() if k not in ("line", "issues", "requested_split")}
        content["spec"] = spec
        old = current.get(r["source_key"])
        changed = old is not None and old["digest"] != digest(content)
        r["outcome"] = "新增" if not old else "变更" if changed else "复用"
        r["sample_revision"] = old["revision"] + int(changed) if old else 1
        if changed:
            r["changes"] = [k for k, v in content.items() if old["payload"].get(k) != v]
        r["content"] = content


def insert_batch(db, key, did, meta, scan, fingerprint, revision, counts):
    source = meta["source_id"]
    return db.execute("""INSERT INTO data_batches(project_id,dataset_id,source_id,external_id,revision,
        metadata,permission,manifest_sha256,digest,counts,actor) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'admin')
        RETURNING id""", (key, did, source, meta["external_id"], revision, Jsonb(meta), Jsonb(scan["grant"]),
                          scan["manifest_sha256"], fingerprint, Jsonb(counts))).fetchone()["id"]


def save(db, key, did, meta, scan, fingerprint, revision, counts):
    source = meta["source_id"]
    bid = insert_batch(db, key, did, meta, scan, fingerprint, revision, counts)
    for r in scan["rows"]:
        identity = (key, source, r["source_key"])
        content = r.pop("content", None)
        if r["outcome"] == "新增":
            db.execute("INSERT INTO data_samples VALUES(%s,%s,%s)", identity)
        if r["outcome"] in ("新增", "变更"):
            db.execute("INSERT INTO sample_revisions VALUES(%s,%s,%s,%s,%s,%s)",
                       (*identity, r["sample_revision"], digest(content), Jsonb(content)))
        db.execute("INSERT INTO data_batch_rows VALUES(%s,%s,%s,%s,%s,%s,%s,%s)",
                   (key, bid, r["line"], source, r["source_key"], r.get("sample_revision"), r["outcome"], Jsonb(r)))
    return bid


def register(app, connect, render, check_token, secret):
    def back(key, did, bid=None):
        suffix = f"/{did}/batches/{bid}" if bid else f"?dataset_id={did}"
        return RedirectResponse(URL.format(key=key) + suffix, 303)

    @app.get(URL)
    def overview(request: Request, key: int, dataset_id: int = 0):
        with connect() as db:
            p = project(db, key)
            items = db.execute("SELECT * FROM datasets WHERE project_id=%s ORDER BY task='inventory', id", (key,)).fetchall()
            selected = next((x for x in items if not dataset_id or x["id"] == dataset_id), None)
            if dataset_id and not selected:
                raise HTTPException(404, "数据集不存在")
            permissions = worker("sources", p) if items else []
            bound, available, active, owners = {}, {}, {}, {}
            manual = []
            for ds in items:
                saved, grants, linked = bindings(db, p, ds, permissions)
                if not any("snapshot" in g for g in (*saved.values(), *grants.values())):
                    manual.append(ds)
                bound.update(saved)
                available.update(grants)
                active.update(linked)
                owners.update({s: ds for s in grants})
            available = dict(sorted(available.items(), key=lambda pair: pair[1].get("folder", pair[0]).casefold()))
            batches = db.execute("""SELECT id,dataset_id,external_id,revision,source_id,metadata,counts,created_at,manifest_sha256
                FROM data_batches WHERE project_id=%s ORDER BY id DESC""", (key,)).fetchall()
            drafts = db.execute("""SELECT d.*,array_agg(m.batch_id) AS ids,job.id AS job_id,job.state
                FROM dataset_drafts d JOIN draft_batches m ON m.project_id=d.project_id AND m.draft_id=d.id
                LEFT JOIN LATERAL (SELECT id,state FROM dataset_jobs j
                    WHERE j.project_id=d.project_id AND j.draft_id=d.id AND j.revision=d.revision
                    ORDER BY j.id DESC LIMIT 1) job ON true
                WHERE d.project_id=%s GROUP BY d.project_id,d.id,job.id,job.state ORDER BY d.id DESC""", (key,)).fetchall()
        batches = [b for b in batches if visible(b, active) and owners[b["source_id"]]["id"] == b["dataset_id"]]
        visible_ids = {b["id"] for b in batches}
        visible_drafts = [d for d in drafts if visible_ids.issuperset(d["ids"])]
        drafts = [d for d in visible_drafts if not d["cancelled_at"]]
        cancelled = [d for d in visible_drafts if d["cancelled_at"]]
        imported = {b["source_id"]: b for b in reversed(batches) if b["metadata"]["spec"] == DIRECTORY}
        docs = {doc["sha256"]: doc for g in available.values() for doc in g.get("docs", [])}
        return render(request, "datasets", p=p, ds=selected, items=items, manual=manual, owners=owners, available=available,
                      bound=bound, docs=docs, active=active, batches=batches, drafts=drafts, cancelled=cancelled,
                      imported=imported, digest=digest)

    @app.post(URL)
    def create(key: int, form: Dataset = Form()):
        check_token(form.token)
        classes = [v.strip() for v in form.classes.replace("，", ",").split(",")]
        if not all(c and c.isprintable() and len(c) <= 100 for c in classes) or len(set(classes)) != len(classes):
            raise HTTPException(422, "类别为空、重复或无效")
        with connect() as db:
            checked(db, key, form)
            item = db.execute("""INSERT INTO datasets(project_id,code,owner,classes,class_version,negative_policy)
                VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
                (key, form.code, form.owner, Jsonb(classes), form.class_version, form.negative_policy)).fetchone()
            if not item:
                raise HTTPException(409, "数据集编码已登记")
        return back(key, item["id"])

    @app.post(URL + "/{did}/sources")
    def bind(key: int, did: int, form: Registration = Form()):
        check_token(form.token)
        with connect() as db:
            p = checked(db, key, form)
            ds = dataset(db, key, did)
            _, available, _ = bindings(db, p, ds)
            grant = available.get(form.source_id)
            if not grant or digest(grant) != form.approval:
                raise HTTPException(403, "来源未授权或授权已变化")
            result = db.execute("""INSERT INTO dataset_sources(project_id,dataset_id,source_id,permission)
                VALUES(%s,%s,%s,%s) ON CONFLICT(project_id,source_id) DO UPDATE
                SET permission=excluded.permission,registered_at=now()
                WHERE dataset_sources.dataset_id=excluded.dataset_id""", (key, did, form.source_id, Jsonb(grant)))
            if not result.rowcount:
                raise HTTPException(409, "来源已绑定其他数据集")
        return back(key, did)

    @app.get(URL + "/{did}/batches/{bid}")
    def detail(request: Request, key: int, did: int, bid: int, page: int = 1):
        with connect() as db:
            p = project(db, key)
            ds = dataset(db, key, did)
            batch = db.execute("SELECT * FROM data_batches WHERE project_id=%s AND dataset_id=%s AND id=%s",
                               (key, did, bid)).fetchone()
            if not batch:
                raise HTTPException(404, "批次不存在")
            _, _, active = bindings(db, p, ds)
            if not visible(batch, active):
                raise HTTPException(403, "来源未授权")
            paging = pages(sum(batch["counts"].values()) - batch["counts"]["问题"], page)
            rows = batch_rows(db, key, bid, page)
        return render(request, "datasets", p=p, ds=ds, batch=batch, rows=rows,
                      source=active[batch["source_id"]], **paging)

    def steps(request, key, did, form, confirm, page):
        if form.start > form.end:
            raise HTTPException(422, "起止时间无效")
        meta = form.model_dump(mode="json", include=set(Batch.model_fields) - {"token", "revision"})
        source = form.source_id
        with connect() as db:
            p = checked(db, key, form, False)
            ds = dataset(db, key, did)
            _, _, active = bindings(db, p, ds)
        if source not in active:
            raise HTTPException(403, "来源未登记或授权已变化")
        grant = active[source]
        directory = "snapshot" in grant
        if directory:
            if (meta["start"] != grant["indexed_at"] or meta["end"] != grant["indexed_at"]
                    or form.sampling != "目录索引" or form.spec != DIRECTORY or form.manifest_id != "all"
                    or form.purpose != "目录盘点" or form.purpose not in grant["purposes"]
                    or form.external_id != source):
                raise HTTPException(409, "目录索引参数已变化，请刷新")
            paging = pages(grant["count"], page)
            scan = dict(grant=grant, manifest_sha256=digest(grant["manifests"]))
            fingerprint = digest([key, did, source, DIRECTORY, grant["count"], scan["manifest_sha256"]])
            if not confirm:
                rows = [row for chunk in directory_rows(p, grant, page) for row in chunk]
        else:
            if not form.external_id or form.spec == DIRECTORY:
                raise HTTPException(422, "批次号或标注规范无效")
            scan = worker("scan", p, dataset=ds["code"], **{k: meta[k] for k in
                          ("source_id", "manifest_id", "purpose", "start", "end")})
            fingerprint = digest([key, did, meta, scan["manifest_sha256"], scan["rows"]])
        with connect() as db:
            p = checked(db, key, form)
            _, _, current = bindings(db, p, ds)
            if active[source] != scan["grant"] or current.get(source) != scan["grant"]:
                raise HTTPException(409, "授权已变化")
            latest = db.execute("""SELECT * FROM data_batches WHERE project_id=%s AND source_id=%s
                AND external_id=%s ORDER BY revision DESC LIMIT 1""", (key, source, form.external_id)).fetchone()
            head = db.execute("SELECT coalesce(max(id),0) AS id FROM data_batches WHERE project_id=%s AND source_id=%s",
                              (key, source)).fetchone()["id"]
            replay = latest and latest["digest"] == fingerprint
            expires = form.expires if confirm else int(time.time()) + 600
            binding = [fingerprint, digest(scan["grant"]), form.revision, form.head if confirm else head, expires]
            signature = hmac.digest(secret, json.dumps(binding).encode(), "sha256").hex()
            if confirm:
                if (expires <= time.time() or not hmac.compare_digest(form.signature.encode(), signature.encode())
                        or (not replay and form.head != head)):
                    raise HTTPException(409, "预览已失效，请重新预览")
                if replay:
                    return back(key, did, latest["id"])
            if directory:
                counts = {"隔离": grant["count"], "问题": grant["count"]}
            elif replay:
                rows = batch_rows(db, key, latest["id"])
                for r in rows:
                    if r.get("sample_revision"):
                        r["outcome"] = "复用"
                        r.pop("changes", None)
            else:
                rows = scan["rows"]
                classify(db, key, source, rows, form.spec)
            if not directory:
                counts = dict(Counter(r["outcome"] for r in rows))
                counts["问题"] = sum(len(r["issues"]) + int("quarantine" in r) for r in rows)
                paging = pages(len(rows), page)
            revision = latest["revision"] + int(not replay) if latest else 1
            changed = bool(not replay and (latest or counts.get("变更")))
            if confirm:
                if changed and form.confirm_change != "yes":
                    raise HTTPException(409, "请确认变更")
                if directory:
                    bid = insert_batch(db, key, did, meta, scan, fingerprint, revision, counts)
                    with db.cursor().copy("""COPY data_batch_rows
                            (project_id,batch_id,line,source_id,source_key,outcome,payload) FROM STDIN""") as copy:
                        for chunk in directory_rows(p, grant):
                            for r in chunk:
                                copy.write_row((key, bid, r["line"], source, r["source_key"], "隔离", Jsonb(r)))
                            yield chunk[-1]["line"]
                    if bindings(db, p, ds)[2].get(source) != grant:
                        raise HTTPException(409, "授权已变化")
                    return back(key, did, bid)
                return back(key, did, save(db, key, did, meta, scan, fingerprint, revision, counts))
            delta = []
            if not directory and latest and not replay and visible(latest, current):
                delta = [k for k in meta if latest["metadata"].get(k) != meta[k]]
                if latest["manifest_sha256"] != scan["manifest_sha256"]:
                    delta.append("清单")
                if latest["permission"] != scan["grant"]:
                    delta.append("来源授权")
                old = {r["source_key"]: r for r in batch_rows(db, key, latest["id"])}
                delta.extend("移除 " + k for k in old.keys() - {r["source_key"] for r in rows})
                for r in rows:
                    prior = old.get(r["source_key"], {})
                    r["changes"] = [k for k in r if k not in ("outcome", "sample_revision", "content", "changes")
                                    and prior.get(k) != r[k]]
        if not directory:
            rows = rows[(page-1)*PAGE_SIZE:page*PAGE_SIZE]
        batch = dict(metadata=meta, revision=revision, counts=counts, manifest_sha256=scan["manifest_sha256"])
        return render(request, "datasets", p=p, ds=ds, source=grant, batch=batch, rows=rows, delta=delta, preview=True,
                      expires=expires, head=head, signature=signature, changed=changed, replay=replay, **paging)

    def process(request, key, did, form, confirm, page=1):
        check_token(form.token)
        operation = steps(request, key, did, form, confirm, page)
        # The generator returns the final response only after the transaction exits.
        def events():
            try:
                while True:
                    yield json.dumps({"processed": next(operation)}) + "\n"
            except StopIteration as done:
                yield json.dumps({"location": done.value.headers["location"]}) + "\n"
            except HTTPException as exc:
                yield json.dumps({"error": exc.detail}) + "\n"
            finally:
                operation.close()

        if confirm and form.spec == DIRECTORY and request.headers.get("accept") == "application/x-ndjson":
            return StreamingResponse(events(), media_type="application/x-ndjson")
        try:
            while True:
                next(operation)
        except StopIteration as done:
            return done.value

    @app.post(URL + "/{did}/batches/preview")
    def preview(request: Request, key: int, did: int, form: Preview = Form(), page: int | None = None):
        return process(request, key, did, form, False, form.page if page is None else page)

    @app.post(URL + "/{did}/batches/confirm")
    def confirm(request: Request, key: int, did: int, form: Confirmation = Form()):
        return process(request, key, did, form, True)
