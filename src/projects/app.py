import asyncio
import json
import hashlib
import hmac
import mimetypes
import re
import stat
import os
import posixpath
import secrets
import socket
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import psycopg
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from psycopg.rows import dict_row
from starlette.middleware.trustedhost import TrustedHostMiddleware
from . import compare, datasets, history, models, quality, splits
from .batch_view import batch_row

templates = Jinja2Templates(directory=Path(__file__).parent)
catalog = Path("/catalog/projects.json")
password = os.environ["ADMIN_PASSWORD"]
form_key = bytes.fromhex(os.environ["FORM_KEY"])
if len(form_key) != 32:
    raise RuntimeError("FORM_KEY 必须是 32 字节的十六进制密钥")
csrf = hmac.digest(form_key, b"csrf:" + password.encode(), "sha256").hex()
preview_key = hmac.digest(form_key, b"checkpoint:" + password.encode(), "sha256")
host = "ESGAIserver"
hong_kong = ZoneInfo("Asia/Hong_Kong")


def hk_time(value, date_only=False):
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return value
    if not isinstance(value, datetime) or value.tzinfo is None:
        return value
    local = value.astimezone(hong_kong)
    return local.date().isoformat() if date_only else local.isoformat(" ", timespec="seconds")


templates.env.filters["hk_time"] = hk_time
templates.env.filters["batch_row"] = batch_row


def auth(user: HTTPBasicCredentials = Depends(HTTPBasic())):
    if user.username != "admin" or not secrets.compare_digest(user.password.encode(), password.encode()):
        raise HTTPException(401, "登录失败", headers={"WWW-Authenticate": "Basic"})


def connect():
    return psycopg.connect(host="db", user="registry", dbname="postgres", row_factory=dict_row)


@asynccontextmanager
async def startup(app):
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS projects(
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            host text NOT NULL, path text NOT NULL, code text NOT NULL,
            name text NOT NULL, description text NOT NULL, owner text NOT NULL,
            category text NOT NULL, tasks text NOT NULL, framework text NOT NULL,
            git_ref text NOT NULL, tags text NOT NULL, status text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(), revision integer NOT NULL DEFAULT 1,
            UNIQUE(host,path), UNIQUE(code))""")
        history.setup(db)
        models.setup(db)
        datasets.setup(db)
        quality.setup(db)
        splits.setup(db)
    app.state.quality_loop = asyncio.get_running_loop()
    app.state.quality_wake = asyncio.Event()
    dispatcher = asyncio.create_task(quality.dispatch(connect, app.state.quality_wake))
    try:
        yield
    finally:
        dispatcher.cancel()
        await asyncio.gather(dispatcher, return_exceptions=True)


app = FastAPI(lifespan=startup, dependencies=[Depends(auth)], openapi_url=None)
mimetypes.add_type("font/woff2", ".woff2")
app.mount("/fonts", StaticFiles(directory=Path(__file__).with_name("fonts")), name="fonts")
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.get("/viewer.js")
def viewer_script():
    return Response(Path(__file__).with_name("viewer.js").read_bytes(), media_type="text/javascript")


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "public, max-age=86400" if request.url.path.startswith("/fonts/") else "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'"
    return response


class Card(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_max_length=160)
    code: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    name: str = Field(min_length=1)
    path: str
    description: str = Field(max_length=1200)
    owner: str
    category: str
    tasks: str = Field(min_length=1)
    framework: str
    git_ref: str
    tags: str
    status: str = Field(pattern="^(待核实|研发中|维护中|已归档)$")


def snapshot():
    try:
        return json.loads(catalog.read_text())
    except (OSError, ValueError):
        raise HTTPException(503, "扫描清单不可用，请运行 tools/refresh.sh")


def render(request, view, **data):
    snap = snapshot()
    return templates.TemplateResponse(request=request, name="index.html", context=dict(
        view=view, token=csrf, host=host, catalog=snap["projects"], stamp=snap["time"][:16], **data))


@app.get("/")
def index(request: Request, q: str = "", task: str = "", owner: str = "", status: str = ""):
    with connect() as db:
        rows = db.execute("""SELECT * FROM projects WHERE status <> '待登记' ORDER BY id DESC""").fetchall()
        counts = Counter(v["project_id"] for v in models.versions(db) if v["verification"] == "已核验")
    items = [p for p in rows if (not status or status == p["status"])
             and (not owner or owner == (p["owner"] or "待核实"))
             and (not task or task in p["tasks"].split(","))
             and q.strip().casefold() in " ".join(str(v) for v in p.values()).casefold()]
    return render(request, "list", rows=rows, items=items, counts=counts,
                  tasks=sorted({t for p in rows for t in p["tasks"].split(",")}),
                  owners=sorted({p["owner"] or "待核实" for p in rows}))


@app.get("/scan")
def scan(request: Request):
    with connect() as db:
        known = {p["path"]: p["status"] for p in db.execute("SELECT path,status FROM projects")}
    return render(request, "scan", known=known)


@app.get("/new")
def new(request: Request, path: str = ""):
    hint = snapshot()["projects"].get(path, {})
    if hint:
        with connect() as db:
            draft = db.execute("SELECT * FROM projects WHERE path=%s AND status='待登记'", (path,)).fetchone()
        if draft:
            return render(request, "form", p=draft)
    code = posixpath.basename(path)
    return render(request, "form", p=dict(path=path, code=code, name=hint.get("title") or code,
                                         git_ref=hint.get("git", "")))


@app.get("/projects/{key}")
def project(request: Request, key: int, edit: bool = False, confirm: bool = False):
    with connect() as db:
        p = models.project(db, key)
        if confirm or edit:
            return render(request, "confirm" if confirm else "form", p=p)
        versions = models.versions(db, key)
        source = import_snapshot(p["path"]).get("projects", {}).get(p["path"], {})
        current = history.latest(db, p)
        summary = None
        if "rows" in source:
            plan = history.preview(db, p, source, current=current)["plan"]
            summary = compare.run_summary(current, source, plan)
        deployments = db.execute("""
            SELECT e.version_id,e.kind,e.evidence,e.created_at,m.name,v.version
            FROM model_events e JOIN model_versions v ON v.id=e.version_id
            JOIN models m ON m.id=v.model_id WHERE v.project_id=%s AND
              (e.kind='配置引用' OR (e.kind='生命周期' AND e.evidence->>'状态'='Production'))
            ORDER BY e.id DESC""", (key,)).fetchall()
    return render(request, "detail", p=p, source=source, summary=summary, saved=len(current),
                  deployments=deployments, versions=versions, lifecycle=models.STATES,
                  count=sum(v["verification"] == "已核验" for v in versions))


def update_file(path):
    return catalog.parent / "updates" / (hashlib.sha256(path.encode()).hexdigest() + ".json")


def import_snapshot(path, refresh=False):
    update = update_file(path)
    full = catalog.with_name("imports.json")
    try:
        if refresh:
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(95)
                client.connect(str(catalog.with_name("reimport.sock")))
                client.sendall((update.stem + "\n").encode())
                with client.makefile("rb") as stream:
                    digest = stream.readline(66).strip()
            if len(digest) != 64:
                raise ValueError
        latest = update if update.exists() and (
            not full.exists() or update.stat().st_mtime_ns >= full.stat().st_mtime_ns) else full
        raw = latest.read_bytes()
        if refresh and hashlib.sha256(raw).hexdigest().encode() != digest:
            raise ValueError
        snap = json.loads(raw)
        if snap.get("source") != "runs":
            raise ValueError
        return snap
    except (OSError, ValueError):
        if refresh:
            raise HTTPException(503, "重新扫描失败，请检查 runs/ 目录及扫描服务。未写入实验记录。")
        return {}


def figure(digest: str):
    if not re.fullmatch("[a-f0-9]{64}", digest):
        raise HTTPException(404)
    try:
        fd = os.open(catalog.parent / "figures" / digest, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise HTTPException(404)
            raw = f.read(4 * 1024 * 1024 + 1)
    except OSError:
        raise HTTPException(404)
    if hashlib.sha256(raw).hexdigest() != digest or not raw.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        raise HTTPException(404)
    return Response(raw, media_type="image/png" if raw.startswith(b"\x89") else "image/jpeg",
                    headers={"X-Content-Type-Options": "nosniff"})


def epoch_columns(item):
    return list(dict.fromkeys(k for row in item["metrics"].get("逐轮", []) for k in row if k != "epoch"))


@app.get("/projects/{key}/results")
def results(request: Request, key: int, uid: str, line: int = 0, revision: int = 0, image: str = ""):
    with connect() as db:
        p = db.execute("SELECT * FROM projects WHERE id=%s AND status <> '待登记'", (key,)).fetchone()
        if not p or (not revision and p["status"] == "已归档"):
            raise HTTPException(404)
        snap = import_snapshot(p["path"])
        source = snap.get("projects", {}).get(p["path"], {})
        if revision:
            row = db.execute("SELECT payload,batch_id FROM runs WHERE project_id=%s AND run_id=%s AND revision=%s",
                             (key, uid, revision)).fetchone()
            item = history.canonical(row["payload"]) if row else None
            if item and item.get("directory") not in history.visible_dirs(source):
                item = None
        else:
            item = next((r for r in source.get("rows", []) if r["line"] == line
                         and r.get("data", {}).get("run_id") == uid), None)
        if not item:
            raise HTTPException(404, "该记录不可用，请返回历史实验刷新")
        if image and any(f.get("digest") == image for f in item.get("figures", {}).values()):
            return figure(image)
        current_run = any(
            r["revision"] == revision and r["item"]["data"]["run_id"] == uid
            for r in models.options(db, p, snap, include_pending=True))
        can_register = current_run and p["status"] != "已归档"
        registered = []
        if revision and not image:
            registered = db.execute("""
                SELECT v.id,m.name,v.version,v.role,v.state FROM model_versions v
                JOIN models m ON (m.project_id,m.id)=(v.project_id,v.model_id)
                WHERE v.project_id=%s AND v.run_id=%s AND v.revision=%s ORDER BY v.id DESC
            """, (key, uid, revision)).fetchall()
    # Batch images belong to the latest directory snapshot, outside the revision payload.
    directory = item.get("directory")
    batches = source.get("batches", {}).get(directory, {})
    context = source.get("contexts", {}).get(directory, {})
    if revision and not current_run:
        batches = {}
        context = {}
    item = dict(item, figures={**item.get("figures", {}), **batches})
    if image:
        if not any(f.get("digest") == image for f in item.get("figures", {}).values()):
            raise HTTPException(404)
        return figure(image)
    return render(request, "results", p=p, item=item, revision=revision, line=line, columns=epoch_columns(item),
                  registered=registered, lifecycle=models.STATES, show_samples=not revision or current_run,
                  detail=compare.describe(item, context), can_register=can_register,
                  batch_id=row['batch_id'] if revision else None)


@app.get("/projects/{key}/compare")
def comparison(request: Request, key: int, base: str = "", levels: str = ""):
    with connect() as db:
        p = db.execute("SELECT * FROM projects WHERE id=%s AND status <> '待登记'", (key,)).fetchone()
        if not p:
            raise HTTPException(404, "项目不存在")
        snap = import_snapshot(p["path"])
        source = snap.get("projects", {}).get(p["path"], {})
        plan = history.preview(db, p, source)["plan"] if "rows" in source else []
    options = compare.choices(p, source, plan)
    filters = {k: sorted({o[k] for o in options}) for k in ("task", "group", "training", "evaluation")}
    selected = {o["token"]: o for o in options}
    if levels:
        if levels not in selected:
            raise HTTPException(409, "基线已变化，请刷新页面")
        labels = {levels: "当前基线"}
        for token, option in selected.items():
            if token != levels:
                labels[token] = compare.compare(selected[levels], option)["level"]
        return labels
    visible = [o for o in options if all(request.query_params.get(k, "") in ("", o[k]) for k in filters)]
    error = source.get("error")
    candidates = list(dict.fromkeys(request.query_params.getlist("candidate")))
    runs, analyses = [], []
    if base or candidates:
        if len(request.query_params.getlist("base")) != 1:
            error = "请选择一个基线实验。"
        elif not candidates:
            error = "请勾选至少一个对比实验。"
        elif base not in selected or any(token not in selected for token in candidates):
            error = "所选实验已变化或不可用，请重新选择。"
        elif base in candidates:
            error = "基线和对比必须选择不同的实验。"
        else:
            runs = [selected[base], *(selected[token] for token in candidates)]
            analyses = [compare.compare(runs[0], run) for run in runs[1:]]
    last = [run["item"]["metrics"].get("epochs.末轮", {}) for run in runs]
    keys = sorted({k for row in last for k in row if k.startswith(("metrics/", "val/", "train/"))})
    return render(request, "compare", p=p, options=visible, filters=filters, error=error,
                  candidates=candidates, runs=runs, analyses=analyses, last=last, metric_keys=keys,
                  sections=compare.evaluation_rows(analyses), labels=compare.LABELS,
                  best=compare.best_values(last, keys),
                  excluded=len(plan)-len(options),
                  scanned=snap.get("time", "")[:19])


@app.get("/projects/{key}/history/batches/{batch}")
def import_batch(request: Request, key: int, batch: int):
    with connect() as db:
        p = models.project(db, key)
        job = db.execute("SELECT id,created_at,receipt FROM import_jobs WHERE project_id=%s AND id=%s",
                         (key, batch)).fetchone()
        if not job:
            raise HTTPException(404, "导入批次不存在")
        totals = db.execute("""SELECT count(DISTINCT run_id) FILTER (WHERE batch_id < %s) AS prior,
                                      count(DISTINCT run_id) AS saved
                               FROM runs WHERE project_id=%s AND batch_id<=%s""", (batch, key, batch)).fetchone()
        rows = db.execute("""SELECT run_id,revision,payload FROM runs
                             WHERE project_id=%s AND batch_id=%s ORDER BY run_id""", (key, batch)).fetchall()
    source = import_snapshot(p["path"]).get("projects", {}).get(p["path"], {})
    visible = history.visible_dirs(source)
    runs = [dict(r, payload=item) for r in rows
            if (item := history.canonical(r["payload"])).get("directory") in visible]
    return render(request, "history", p=p, batch_detail=job, run_counts=totals, runs=runs, hidden=len(rows)-len(runs))


@app.api_route("/projects/{key}/history", methods=["GET", "POST"])
def experiments(request: Request, key: int, token: str = Form(""), digest: str = Form(""),
                action: str = Form("confirm"), batch: int = 0, refreshed: bool = False, register: bool = False,
                training: str = "", evaluation: str = "", pending: bool = False):
    writing = request.method == "POST"
    if writing:
        check_token(token)
    with connect() as db:
        p = db.execute("SELECT * FROM projects WHERE id=%s FOR UPDATE", (key,)).fetchone()
        if not p or p["status"] == "待登记":
            raise HTTPException(404, "项目不存在")
        if writing and p["status"] == "已归档":
            raise HTTPException(409, "已归档项目只允许查看历史")
        reimport = writing and action == "reimport"
        scan_error = ""
        try:
            snap = import_snapshot(p["path"], refresh=reimport)
        except HTTPException as exc:
            if not reimport or exc.status_code != 503:
                raise
            scan_error = exc.detail
            snap = import_snapshot(p["path"])
        source = snap.get("projects", {}).get(p["path"], {})
        available = "rows" in source and p["status"] != "已归档"
        if writing and not scan_error:
            if not available:
                raise HTTPException(409, "当前项目没有可导入的快照")
            job = history.confirm(db, p, source, None if reimport else digest)
            query = f"batch={job}" if job else "refreshed=true"
            return RedirectResponse(f"/projects/{key}/history?{query}", 303)
        result = history.preview(db, p, source) if available else None
        if register and not writing:
            if p["status"] == "已归档":
                raise HTTPException(409, "已归档项目只读")
            return render(request, "models", picking=True, p=p, result=result, source=source)
        entries = []
        filters = {}
        if result:
            for row, item in zip(result["plan"], source["rows"]):
                if "data" in item:
                    info = compare.describe(item, source.get("contexts", {}).get(item["directory"], {}))
                    row.update(training=info["training"], evaluation=info["evaluation"])
            filters = {k: sorted({r[k] for r in result["plan"] if r[k]}) for k in ("training", "evaluation")}
            entries = [(row, item) for row, item in zip(result["plan"], source["rows"])
                       if (not training or training == row["training"])
                       and (not evaluation or evaluation == row["evaluation"])
                       and (not pending or (row["action"] not in ("冲突", "异常")
                                            and compare.pending(row["training"], row["evaluation"])))]
        runs = []
        if p["status"] == "已归档":
            runs = db.execute("""SELECT * FROM runs WHERE project_id=%s
                               ORDER BY run_id,revision DESC""", (key,)).fetchall()
            visible = history.visible_dirs(source)
            runs = [dict(r, payload=v) for r in runs
                    if (v := history.canonical(r["payload"])).get("directory") in visible]
        jobs = db.execute("SELECT * FROM import_jobs WHERE project_id=%s ORDER BY id DESC", (key,)).fetchall()
    response = render(request, "history", p=p, source=source, result=result, runs=runs,
                      jobs=jobs, batch=batch, refreshed=refreshed, scan_error=scan_error,
                      entries=entries, filters=filters, pending=pending, filtered=bool(training or evaluation or pending),
                      scanned=snap.get("time", "")[:19])
    if scan_error:
        response.status_code = 503
    return response


@app.get("/models")
def model_center(request: Request, project: int = 0, framework: str = "", fmt: str = "", state: str = ""):
    with connect() as db:
        projects = db.execute("SELECT id,name,status FROM projects WHERE status <> '待登记' ORDER BY name").fetchall()
        rows = models.versions(db, project or None)
        tree = []
        if project:
            p = models.project(db, project)
            runs = models.options(db, p, import_snapshot(p["path"]), include_pending=True)
            tree, _ = models.training_tree(runs, rows)
    filtered = [v for v in rows if (not framework or v["framework"] == framework)
                and (not fmt or v["format"] == fmt) and (not state or v["state"] == state)]
    return render(request, "models", projects=projects, project=project, items=filtered, tree=tree, lifecycle=models.STATES,
                  frameworks=sorted({v["framework"] for v in rows}), formats=sorted({v["format"] for v in rows}))


def model_runs(db, p):
    return models.options(db, p, import_snapshot(p["path"]))


@app.get("/projects/{key}/models/new")
def external(request: Request, key: int):
    with connect() as db:
        p = models.project(db, key)
        return registration(request, db, p)


def registration(request, db, p, run=None, path="", role="", result=None, runs=None):
    definitions = db.execute("SELECT * FROM models WHERE project_id=%s ORDER BY name", (p["id"],)).fetchall()
    versions = models.versions(db, p["id"])
    reports = models.reported(run, role) if run else []
    proof = checkpoint_proof(run, role, result["sha256"]) if result and result.get("sha256") else ""
    return render(request, "registration", p=p, run=run, path=path, role=role, result=result,
                  definitions=definitions, defaults=models.definition_defaults(run),
                  versions=versions, reports=reports, proof=proof,
                  suggested=models.auto_parent(run, runs, versions) if run else None,
                  conflict=any(h != result.get("sha256") for h in reports) if result else False)


class StaleForm(Exception):
    pass


def check_token(token):
    if not secrets.compare_digest(token.encode(), csrf.encode()):
        raise StaleForm


@app.exception_handler(StaleForm)
async def stale_form(request: Request, exc: StaleForm):
    params = request.path_params
    if "vid" in params:
        url = f"/models/{params['vid']}"
    elif "key" in params:
        url = f"/projects/{params['key']}"
        if request.url.path.endswith("/history"):
            url += "/history"
        elif "/models" in request.url.path:
            url += "/history?register=true"
    else:
        url = "/"
    return HTMLResponse(f'<meta charset="utf-8"><p role="alert">页面已失效，本次未保存。</p>'
                        f'<a href="{url}">重新打开</a>', status_code=403)


def checkpoint_proof(run, role, digest):
    identity = [run["token"], role, digest, run.get("pending")]
    return hmac.digest(preview_key, json.dumps(identity).encode(), "sha256").hex()


datasets.register(app, connect, render, check_token, preview_key)
quality.register(app, connect, render, check_token)
splits.register(app, connect, render, check_token, preview_key)


@app.post("/projects/{key}/models/check")
def inspect_checkpoint(request: Request, key: int, token: str = Form(), uid: str = Form(),
                       revision: int = Form(), role: str = Form()):
    check_token(token)
    with connect() as db:
        p = models.project(db, key)
        if p["status"] == "已归档":
            raise HTTPException(409, "已归档项目只读")
        runs = models.options(db, p, import_snapshot(p["path"]), include_pending=True)
        run, path = models.source(runs, uid, revision, role)
    result = models.measure(catalog, p, path)
    with connect() as db:
        return registration(request, db, p, run, path, role, result, runs)


@app.post("/projects/{key}/models")
def register_model(key: int, form: models.Registration = Form()):
    check_token(form.token)
    result, run, path = {}, None, form.external
    with connect() as db:
        p = models.project(db, key, write=True)
        if form.uid:
            snap = import_snapshot(p["path"])
            runs = models.options(db, p, snap, include_pending=True)
            run, path = models.source(runs, form.uid, form.revision, form.role)
            if form.snapshot != checkpoint_proof(run, form.role, form.expected):
                raise HTTPException(409, "来源已变化，请重新核验")
            if form.parent < 0:
                suggested = models.auto_parent(run, runs, models.versions(db, key))
                if not suggested or suggested["id"] != -form.parent:
                    raise HTTPException(409, "初始权重对应的父版本已变化，请重新核验")
                parent = models.measure(catalog, p, suggested["path"])
                if parent.get("status") != "已核验" or parent.get("sha256") != suggested["sha256"]:
                    raise HTTPException(409, "父版本权重已变化或不可读取，请重新核验")
                form = form.model_copy(update={"parent": suggested["id"]})
            result = models.measure(catalog, p, path)
            if not form.expected or result.get("sha256") != form.expected:
                raise HTTPException(409, "检查点已变化或不可读取，请重新核验")
            if not run["revision"]:
                current = import_snapshot(p["path"]).get("projects", {}).get(p["path"], {})
                if not current.get("rows"):
                    raise HTTPException(409, "实验快照不可用，请重新选择")
                history.confirm(db, p, current, run["pending"], only_uid=run["target_uid"])
                form = form.model_copy(update={"uid": run["target_uid"], "revision": run["target_revision"]})
            models.record_check(db, p, path, result)
        vid = models.register(db, p, form, run, path, result)
    return RedirectResponse(f"/models/{vid}", 303)


@app.get("/models/{vid}")
def model_detail(request: Request, vid: int):
    return model_page(request, vid)


def model_page(request, vid, draft=None, error=""):
    with connect() as db:
        v = models.version(db, vid)
        p = models.project(db, v["project_id"])
        versions = models.versions(db, p["id"])
        events = db.execute("SELECT * FROM model_events WHERE version_id=%s ORDER BY id DESC", (vid,)).fetchall()
        checks, choices, origin, current = [], {}, None, None
        visible_baselines = set()
        if v["run_id"]:
            checks = db.execute("""SELECT * FROM model_checks WHERE project_id=%s AND path=%s ORDER BY id DESC""",
                                (p["id"], v["path"])).fetchall()
            origin = db.execute("SELECT payload,batch_id FROM runs WHERE project_id=%s AND run_id=%s AND revision=%s",
                                (p["id"], v["run_id"], v["revision"])).fetchone()
            snap = import_snapshot(p["path"])
            source = snap.get("projects", {}).get(p["path"], {})
            directory = history.canonical(origin["payload"])["directory"]
            current = next((r for r in source.get("rows", []) if r.get("directory") == directory), None)
            choices = models.baselines(v, models.options(db, p, snap))
            baseline_ids = [e["evidence"]["对比"]["uid"] for e in events if e["evidence"].get("对比")]
            if baseline_ids:
                visible = history.visible_dirs(source)
                for row in db.execute("SELECT run_id,revision,payload FROM runs WHERE project_id=%s AND run_id=ANY(%s)",
                                      (p["id"], baseline_ids)):
                    if history.canonical(row["payload"]).get("directory") in visible:
                        visible_baselines.add((row["run_id"], row["revision"]))
    related = {"评估记录": [], "转换产物": [], "部署信息": []}
    timeline = []
    for event in events:
        kind = event["kind"]
        if kind == "生命周期":
            timeline.append(event)
            if event["evidence"].get("状态") != "Production":
                continue
        section = "部署信息" if kind in ("生命周期", "配置引用") else kind
        related.setdefault(section, []).append(event)
    tree = models.forest({x["id"]: dict(version=x, parent=x["parent_id"]) for x in versions})
    return render(request, "model", v=v, p=p, origin=origin, checks=checks, events=timeline, versions=versions, tree=tree,
                  related=related, draft=draft, error=error, current=current, visible_baselines=visible_baselines,
                  columns=epoch_columns(origin["payload"]) if origin else [],
                  choices=choices, lifecycle=models.STATES)


@app.post("/models/{vid}/verify")
def verify_model(vid: int, token: str = Form()):
    check_token(token)
    with connect() as db:
        v = models.version(db, vid)
        p = models.project(db, v["project_id"], write=True)
        if not v["run_id"]:
            raise HTTPException(409, "不支持复核")
        result = models.measure(catalog, p, v["path"])
        models.record_check(db, p, v["path"], result)
    return RedirectResponse(f"/models/{vid}", 303)


@app.post("/models/{vid}/events")
def model_event(request: Request, vid: int, form: models.Entry = Form()):
    try:
        check_token(form.token)
    except StaleForm:
        if request.headers.get("sec-fetch-site") != "same-origin" or form.kind != "生命周期":
            raise
        response = model_page(request, vid, draft=form, error="页面已更新，本次未保存。请核对后再次保存。")
        response.status_code = 403
        return response
    if form.kind != "生命周期":
        raise HTTPException(400, "模型卡仅支持更新生命周期")
    try:
        with connect() as db:
            p = models.project(db, models.version(db, vid)["project_id"], write=True)
            v = models.version(db, vid)
            choices = models.baselines(v, model_runs(db, p)) if form.state in ("Candidate", "Staging") else {}
            saved = models.append(db, v, form, choices, catalog)
        # The failed checkpoint observation must commit before rendering the updated card.
        if not saved:
            raise HTTPException(409, "当前文件与登记版本不符或无法核验，状态未改变。")
    except HTTPException as exc:
        if exc.status_code not in (400, 409, 503):
            raise
        response = model_page(request, vid, draft=form, error=exc.detail)
        response.status_code = exc.status_code
        return response
    return RedirectResponse(f"/models/{vid}", 303)


@app.post("/projects/{key}/return")
def return_project(key: int, token: str = Form(), revision: int = Form()):
    check_token(token)
    with connect() as db:
        row = db.execute("""UPDATE projects SET status='待登记', revision=revision+1
                            WHERE id=%s AND revision=%s AND status <> '待登记'
                            RETURNING path""", (key, revision)).fetchone()
        if not row:
            raise HTTPException(409, "项目已变化，请刷新后重新确认")
        if row["path"] not in snapshot()["projects"]:
            raise HTTPException(409, "扫描清单缺少该目录，请先刷新清单。项目仍保留在台账中。")
        db.execute("UPDATE dataset_sources SET permission='{}' WHERE project_id=%s", (key,))
    return RedirectResponse("/scan", 303)


@app.post("/save")
def save(request: Request, token: str = Form(), key: int = Form(0), revision: int = Form(0),
         code: str = Form(""), name: str = Form(""), path: str = Form(""),
         description: str = Form(""), owner: str = Form(""), category: str = Form(""),
         tasks: str = Form(""), framework: str = Form(""), git_ref: str = Form(""),
         tags: str = Form(""), status: str = Form(""), restore: bool = Form(False)):
    check_token(token)
    fields = {k: v for k, v in locals().items() if k in Card.model_fields}
    fields["tasks"] = ",".join(dict.fromkeys(t.strip() for t in tasks.replace("，", ",").split(",") if t.strip()))
    fields["path"] = posixpath.normpath(path.strip())
    try:
        card = Card(**fields)
        if any("\x00" in v for v in fields.values()) or ".." in path.split("/"):
            raise ValueError
        if (not key or restore) and (card.path not in snapshot()["projects"] or card.status == "已归档"):
            raise ValueError
    except (ValueError, ValidationError):
        return Response("请检查目录、项目编码、任务类型和字段长度，返回上一页修改。", 400, media_type="text/plain")
    values = card.model_dump()
    try:
        with connect() as db:
            if key:
                row = db.execute("""UPDATE projects SET name=%(name)s, description=%(description)s,
                    owner=%(owner)s, category=%(category)s, tasks=%(tasks)s, framework=%(framework)s,
                    git_ref=%(git_ref)s, tags=%(tags)s, status=%(status)s, revision=revision+1
                    WHERE id=%(id)s AND revision=%(revision)s AND path=%(path)s AND code=%(code)s
                    AND (status='待登记')=%(restore)s
                    RETURNING id""", dict(values, id=key, revision=revision, restore=restore)).fetchone()
                if not row:
                    raise HTTPException(409, "项目已变化，请刷新后重新编辑")
            else:
                row = db.execute("""INSERT INTO projects
                    (host,path,code,name,description,owner,category,tasks,framework,git_ref,tags,status)
                    VALUES (%(host)s,%(path)s,%(code)s,%(name)s,%(description)s,%(owner)s,
                    %(category)s,%(tasks)s,%(framework)s,%(git_ref)s,%(tags)s,%(status)s)
                    RETURNING id""", dict(values, host=host)).fetchone()
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, "编码或路径已占用，请查看项目总览或从扫描候选重新登记")
    return RedirectResponse(f"/projects/{row['id']}", 303)
