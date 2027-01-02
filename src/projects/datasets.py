"""Project-scoped offline batch registration and import."""
import hashlib
import hmac
import json
import time
from collections import Counter
from typing import Annotated, Literal
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from fastapi import Form, HTTPException, Request
from fastapi.responses import RedirectResponse
from psycopg.types.json import Jsonb
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .models import project

URL = "/projects/{key}/datasets"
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
    external_id: Code
    purpose: Text
    sampling: Text
    spec: Code
    start: AwareDatetime
    end: AwareDatetime


class Confirmation(Batch):
    expires: int
    head: int
    signature: str
    confirm_change: str = ""


def worker(action, p, **params):
    query = urlencode(dict(project_id=p["id"], revision=p["revision"], **params))
    try:
        with urlopen(f"http://dataset-worker:8000/{action}?{query}", timeout=45) as response:
            return json.load(response)
    except HTTPError as e:
        if e.code in (403, 409, 413, 422):
            raise HTTPException(e.code, json.load(e)["detail"])
        raise HTTPException(503, "采集端不可用")
    except (OSError, ValueError):
        raise HTTPException(503, "采集端不可用")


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


def bindings(db, p, ds):
    rows = db.execute("SELECT source_id,permission FROM dataset_sources WHERE project_id=%s AND dataset_id=%s",
                      (p["id"], ds["id"]))
    bound = {r["source_id"]: r["permission"] for r in rows}
    grants = {g["source_id"]: g for g in worker("sources", p) if g["dataset"] == ds["code"]
              and (g["revision"] == p["revision"] or bound.get(g["source_id"]) == g)}
    active = {s: g for s, g in grants.items() if bound.get(s) == g}
    return bound, grants, active


def visible(batch, active):
    g = active.get(batch["source_id"])
    m = batch["metadata"]
    return (g and m["purpose"] in g["purposes"] and m["manifest_id"] in g["manifests"]
            and g["manifests"][m["manifest_id"]] in (None, batch["manifest_sha256"])
            and (g["history_checked"] or batch["counts"].get("隔离")))


def batch_rows(db, key, bid):
    return [r["payload"] for r in db.execute(
        "SELECT payload FROM data_batch_rows WHERE project_id=%s AND batch_id=%s ORDER BY line", (key, bid))]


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


def save(db, key, did, meta, scan, fingerprint, revision, counts):
    source = meta["source_id"]
    bid = db.execute("""INSERT INTO data_batches(project_id,dataset_id,source_id,external_id,revision,
        metadata,permission,manifest_sha256,digest,counts,actor) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'admin')
        RETURNING id""", (key, did, source, meta["external_id"], revision, Jsonb(meta), Jsonb(scan["grant"]),
                          scan["manifest_sha256"], fingerprint, Jsonb(counts))).fetchone()["id"]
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
            items = db.execute("SELECT * FROM datasets WHERE project_id=%s ORDER BY id", (key,)).fetchall()
            ds = dataset(db, key, dataset_id) if dataset_id else next(iter(items), None)
            bound, available, active = bindings(db, p, ds) if ds else ({}, {}, {})
            batches = db.execute("""SELECT id,external_id,revision,source_id,metadata,counts,created_at,manifest_sha256
                FROM data_batches WHERE project_id=%s AND dataset_id=%s ORDER BY id DESC""",
                (key, ds["id"] if ds else None)).fetchall()
        return render(request, "datasets", p=p, items=items, ds=ds, available=available, bound=bound,
                      active=active, batches=[b for b in batches if visible(b, active)], digest=digest)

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
    def detail(request: Request, key: int, did: int, bid: int):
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
            rows = batch_rows(db, key, bid)
        return render(request, "datasets", p=p, ds=ds, batch=batch, rows=rows)

    def process(request, key, did, form, confirm):
        check_token(form.token)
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
            if replay:
                rows = batch_rows(db, key, latest["id"])
                for r in rows:
                    if r.get("sample_revision"):
                        r["outcome"] = "复用"
                        r.pop("changes", None)
            else:
                rows = scan["rows"]
                classify(db, key, source, rows, form.spec)
            counts = dict(Counter(r["outcome"] for r in rows))
            counts["问题"] = sum(len(r["issues"]) + int("quarantine" in r) for r in rows)
            revision = latest["revision"] + int(not replay) if latest else 1
            changed = bool(not replay and (latest or counts.get("变更")))
            if confirm:
                if changed and form.confirm_change != "yes":
                    raise HTTPException(409, "请确认变更")
                return back(key, did, save(db, key, did, meta, scan, fingerprint, revision, counts))
            delta = []
            if latest and not replay and visible(latest, current):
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
        batch = dict(metadata=meta, revision=revision, counts=counts, manifest_sha256=scan["manifest_sha256"])
        return render(request, "datasets", p=p, ds=ds, batch=batch, rows=rows, delta=delta, preview=True,
                      expires=expires, head=head, signature=signature, changed=changed, replay=replay)

    @app.post(URL + "/{did}/batches/preview")
    def preview(request: Request, key: int, did: int, form: Batch = Form()):
        return process(request, key, did, form, False)

    @app.post(URL + "/{did}/batches/confirm")
    def confirm(request: Request, key: int, did: int, form: Confirmation = Form()):
        return process(request, key, did, form, True)
