import json
import os
import posixpath
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from psycopg.rows import dict_row
from starlette.middleware.trustedhost import TrustedHostMiddleware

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
    yield


app = FastAPI(lifespan=startup, dependencies=[Depends(auth)], openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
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
        rows = db.execute("SELECT * FROM projects WHERE status <> '待登记' ORDER BY id DESC").fetchall()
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
        p = db.execute("SELECT * FROM projects WHERE id=%s", (key,)).fetchone()
    if not p or p["status"] == "待登记":
        raise HTTPException(404, "项目不存在")
    if confirm:
        return render(request, "confirm", p=p)
    return render(request, "form" if edit else "detail", p=p)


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
