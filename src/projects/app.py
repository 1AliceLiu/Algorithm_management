import json
import hashlib
import mimetypes
import re
import stat
import os
import posixpath
import secrets
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from psycopg.rows import dict_row
from starlette.middleware.trustedhost import TrustedHostMiddleware
from . import compare, history

templates = Jinja2Templates(directory=Path(__file__).parent)
catalog = Path("/catalog/projects.json")
password = os.environ["ADMIN_PASSWORD"]
csrf = secrets.token_urlsafe()
host = "ESGAIserver"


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
    yield


app = FastAPI(lifespan=startup, dependencies=[Depends(auth)], openapi_url=None)
mimetypes.add_type("font/woff2", ".woff2")
app.mount("/fonts", StaticFiles(directory=Path(__file__).with_name("fonts")), name="fonts")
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
    if view == "detail":
        path = data["p"]["path"]
        update = update_file(path)
        if path in snap["projects"] and update.exists() and update.stat().st_mtime_ns > catalog.stat().st_mtime_ns:
            source = import_snapshot(path).get("projects", {}).get(path, {})
            if "rows" in source:
                snap["projects"][path]["rows"] = len(source["rows"])
    return templates.TemplateResponse(request=request, name="index.html", context=dict(
        view=view, token=csrf, host=host, catalog=snap["projects"], stamp=snap["time"][:16], **data))


@app.get("/")
def index(request: Request, q: str = "", task: str = "", owner: str = "", status: str = ""):
    with connect() as db:
        rows = db.execute("""SELECT * FROM projects WHERE status <> '待登记' ORDER BY id DESC""").fetchall()
    items = [p for p in rows if (not status or status == p["status"])
             and (not owner or owner == (p["owner"] or "待核实"))
             and (not task or task in p["tasks"].split(","))
             and q.strip().casefold() in " ".join(str(v) for v in p.values()).casefold()]
    return render(request, "list", rows=rows, items=items,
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
        p = db.execute("""SELECT * FROM projects WHERE id=%s""", (key,)).fetchone()
    if not p or p["status"] == "待登记":
        raise HTTPException(404, "项目不存在")
    if confirm:
        return render(request, "confirm", p=p)
    return render(request, "form" if edit else "detail", p=p)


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


@app.get("/projects/{key}/results")
def results(request: Request, key: int, uid: str, line: int = 0, revision: int = 0, image: str = ""):
    with connect() as db:
        p = db.execute("SELECT * FROM projects WHERE id=%s AND status <> '待登记'", (key,)).fetchone()
        if not p or (not revision and p["status"] == "已归档"):
            raise HTTPException(404)
        source = import_snapshot(p["path"]).get("projects", {}).get(p["path"], {})
        if revision:
            row = db.execute("SELECT payload FROM runs WHERE project_id=%s AND run_id=%s AND revision=%s",
                             (key, uid, revision)).fetchone()
            item = history.canonical(row["payload"]) if row else None
            if item and item.get("directory") not in history.visible_dirs(source):
                item = None
        else:
            item = next((r for r in source.get("rows", []) if r["line"] == line
                         and r.get("data", {}).get("run_id") == uid), None)
    if not item:
        raise HTTPException(404, "该记录不可用，请返回历史实验刷新")
    # Batch images belong to the latest directory snapshot, outside the revision payload.
    directory = item.get("directory")
    batches = source.get("batches", {}).get(directory, {})
    context = source.get("contexts", {}).get(directory, {})
    if revision:
        current = next((r for r in source["rows"] if r.get("directory") == directory), {})
        if item["files"] != current.get("files"):
            batches = {}
            context = {}
    item = dict(item, figures={**item.get("figures", {}), **batches})
    if image:
        if not any(f.get("digest") == image for f in item.get("figures", {}).values()):
            raise HTTPException(404)
        return figure(image)
    epochs = item["metrics"].get("逐轮", [])
    columns = list(dict.fromkeys(k for row in epochs for k in row if k != "epoch"))
    return render(request, "results", p=p, item=item, revision=revision, line=line, columns=columns,
                  detail=compare.describe(item, context))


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


@app.api_route("/projects/{key}/history", methods=["GET", "POST"])
def experiments(request: Request, key: int, token: str = Form(""), digest: str = Form(""),
                action: str = Form("confirm"), batch: int = 0, refreshed: bool = False):
    writing = request.method == "POST"
    if writing and token != csrf:
        raise HTTPException(403, "页面已失效，请刷新")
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
        if result:
            for row, item in zip(result["plan"], source["rows"]):
                if "data" in item:
                    info = compare.describe(item, source.get("contexts", {}).get(item["directory"], {}))
                    row.update(training=info["training"], evaluation=info["evaluation"])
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
                      scanned=snap.get("time", "")[:19])
    if scan_error:
        response.status_code = 503
    return response


@app.post("/projects/{key}/return")
def return_project(key: int, token: str = Form(), revision: int = Form()):
    if token != csrf:
        raise HTTPException(403, "页面已失效，请刷新")
    with connect() as db:
        row = db.execute("""UPDATE projects SET status='待登记', revision=revision+1
                            WHERE id=%s AND revision=%s AND status <> '待登记'
                            RETURNING path""", (key, revision)).fetchone()
        if not row:
            raise HTTPException(409, "项目已变化，请刷新后重新确认")
        if row["path"] not in snapshot()["projects"]:
            raise HTTPException(409, "扫描清单缺少该目录，请先刷新清单。项目仍保留在台账中。")
    return RedirectResponse("/scan", 303)


@app.post("/save")
def save(request: Request, token: str = Form(), key: int = Form(0), revision: int = Form(0),
         code: str = Form(""), name: str = Form(""), path: str = Form(""),
         description: str = Form(""), owner: str = Form(""), category: str = Form(""),
         tasks: str = Form(""), framework: str = Form(""), git_ref: str = Form(""),
         tags: str = Form(""), status: str = Form(""), restore: bool = Form(False)):
    if token != csrf:
        raise HTTPException(403, "页面已失效，请刷新")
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
