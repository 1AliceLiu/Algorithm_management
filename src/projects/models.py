"""Project model ledger. All writers lock the project before assigning a version."""
import hashlib
import json
import re
import socket
from datetime import datetime

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from psycopg.types.json import Jsonb

from . import compare, history

STATES = {"Registered": "已登记", "Evaluating": "评估中", "Candidate": "候选",
          "Staging": "预发布", "Production": "生产使用", "Rejected": "已拒绝", "Archived": "已归档"}


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS models(
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, project_id bigint NOT NULL REFERENCES projects,
        name text NOT NULL, task text NOT NULL, inputs text NOT NULL, outputs text NOT NULL, classes text NOT NULL,
        UNIQUE(project_id,name), UNIQUE(project_id,id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS artifacts(
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, sha256 text NOT NULL UNIQUE, bytes bigint NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS model_versions(
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, project_id bigint NOT NULL, model_id bigint NOT NULL,
        version integer NOT NULL, parent_id bigint, run_id text, revision integer, artifact_id bigint REFERENCES artifacts,
        path text NOT NULL, role text NOT NULL, format text NOT NULL, framework text NOT NULL, card jsonb NOT NULL,
        state text NOT NULL DEFAULT 'Registered', seq integer NOT NULL DEFAULT 0, created_at timestamptz DEFAULT now(),
        FOREIGN KEY(project_id,model_id) REFERENCES models(project_id,id),
        FOREIGN KEY(project_id,run_id,revision) REFERENCES runs(project_id,run_id,revision),
        UNIQUE(project_id,id), FOREIGN KEY(project_id,parent_id) REFERENCES model_versions(project_id,id),
        UNIQUE(model_id,version))""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS model_run_artifact
        ON model_versions(model_id,run_id,revision,role,artifact_id) WHERE run_id IS NOT NULL""")
    db.execute("""CREATE TABLE IF NOT EXISTS model_checks(
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, project_id bigint NOT NULL REFERENCES projects,
        path text NOT NULL, result jsonb NOT NULL, checked_at timestamptz NOT NULL DEFAULT clock_timestamp())""")
    db.execute("""CREATE INDEX IF NOT EXISTS model_check_path ON model_checks(project_id,path,id DESC)""")
    db.execute("""CREATE TABLE IF NOT EXISTS model_events(
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, version_id bigint NOT NULL REFERENCES model_versions,
        kind text NOT NULL, evidence jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now())""")


def project(db, key, write=False):
    p = db.execute("SELECT * FROM projects WHERE id=%s AND status <> '待登记'" +
                   (" FOR UPDATE" if write else ""), (key,)).fetchone()
    if not p:
        raise HTTPException(404, "项目不可用")
    if write and p["status"] == "已归档":
        raise HTTPException(409, "已归档项目只读")
    return p


def versions(db, project_id=None, vid=None):
    sql = """SELECT v.*,m.name,m.task,m.inputs,m.outputs,m.classes,p.name AS project,p.status,p.path AS root,
             a.sha256,c.result,c.checked_at
             FROM model_versions v JOIN models m ON m.id=v.model_id JOIN projects p ON p.id=v.project_id
             LEFT JOIN artifacts a ON a.id=v.artifact_id
             LEFT JOIN LATERAL (SELECT result,checked_at FROM model_checks
                 WHERE project_id=v.project_id AND path=v.path ORDER BY id DESC LIMIT 1) c ON v.run_id IS NOT NULL
             WHERE p.status <> '待登记'"""
    args = []
    if project_id is not None:
        sql += " AND v.project_id=%s"
        args.append(project_id)
    if vid is not None:
        sql += " AND v.id=%s"
        args.append(vid)
    rows = db.execute(sql + " ORDER BY v.id DESC", args).fetchall()
    for v in rows:
        check = v["result"] or {}
        v["verification"] = check.get("status", "待核实")
        if check.get("sha256"):
            if check["sha256"] != v["sha256"]:
                v["verification"] = "文件已替换"
            elif v["card"]["conflict"]:
                v["verification"] = "摘要冲突"
    return rows


def version(db, vid):
    rows = versions(db, vid=vid)
    if not rows:
        raise HTTPException(404, "模型版本不存在")
    return rows[0]


def options(db, p, snap, *, include_pending=False):
    source = snap.get("projects", {}).get(p["path"], {})
    if not source.get("rows"):
        return []
    preview = history.preview(db, p, source)
    runs = compare.choices(p, source, preview["plan"])
    if not include_pending:
        return [r for r in runs if r["revision"]]
    # Pending rows can use a different run_id from the legacy database alias.
    pending = {row["line"]: row for row in preview["plan"] if row["action"] in ("新增", "更新")}
    for run in runs:
        if not run["revision"]:
            row = pending[run["line"]]
            run.update(pending=preview["digest"], target_uid=row["uid"], target_revision=row["version"] + 1)
    return runs


def forest(nodes):
    # Break malformed cycles before constructing nested lists for the template.
    done = set()
    for start in nodes:
        trail = {}
        key = start
        while key in nodes and key not in done:
            if key in trail:
                for member in list(trail)[trail[key]:]:
                    nodes[member].update(parent=None, label="循环引用")
                break
            trail[key] = len(trail)
            key = nodes[key].get("parent")
        done.update(trail)
    roots = []
    for node in nodes.values():
        parent = nodes.get(node.get("parent"))
        (parent.setdefault("children", []) if parent else roots).append(node)
    return roots


def training_tree(runs, versions):
    nodes = {}
    for run in runs:
        item = run["item"]
        directory = item["directory"]
        uid = item["data"]["run_id"]
        registered = [v for v in versions if (v["run_id"], v["revision"]) == (uid, run["revision"])]
        nodes[directory] = dict(run=run, registered=registered, label="初始权重未知")
    for run in runs:
        directory = run["item"]["directory"]
        node = nodes[directory]
        weight = run["context"].get("initial_weight", "")
        resumed = run["context"].get("resumed")
        if weight in (directory+"/weights/best.pt", directory+"/weights/last.pt"):
            node.update(label="断点续训" if resumed or weight.endswith("/last.pt") else "自身引用")
        elif weight.startswith("runs/"):
            node.update(label="来源未匹配", weight=weight)
            parent, _, filename = weight.rpartition("/weights/")
            if parent not in nodes or filename not in ("best.pt", "last.pt"):
                continue
            ref = nodes[parent]["run"]["item"]["files"].get(filename[:-3], {})
            if ref.get("path") == weight:
                node.pop("weight")
                node.update(parent=parent, label=("续训 · " if resumed else "")+filename,
                            readable=ref.get("state") == "可读")
        elif resumed:
            node.update(label="断点续训")
        elif weight:
            nodes.setdefault(("base", weight), dict(base=weight))
            node.update(parent=("base", weight), label="")
    roots = forest(nodes)
    for node in nodes.values():
        if node.get("parent") and node.get("readable"):
            weight = node["run"]["context"]["initial_weight"]
            matches = [v for v in versions if v["run_id"] and v["path"] == weight]
            if (len(matches) == 1 and matches[0] in nodes[node["parent"]]["registered"]
                    and matches[0]["verification"] == "已核验"):
                node["suggested"] = matches[0]
    return roots, nodes


def auto_parent(run, runs, versions):
    _, nodes = training_tree(runs, versions)
    return nodes[run["item"]["directory"]].get("suggested")


def source(runs, uid, revision, role):
    run = next((r for r in runs if r["item"]["data"]["run_id"] == uid and r["revision"] == revision), None)
    if not run or role not in ("best", "last"):
        raise HTTPException(409, "实验或检查点不可用，请重新选择")
    item = run["item"]
    path = item["directory"] + "/weights/" + role + ".pt"
    if item["files"].get(role, {}).get("path") != path:
        raise HTTPException(409, "检查点引用不符")
    return run, path


def measure(catalog, p, path):
    keys = [hashlib.sha256(s.encode()).hexdigest() for s in (p["path"], path)]
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(95)
            client.connect(str(catalog.with_name("reimport.sock")))
            client.sendall((" ".join(keys) + "\n").encode())
            with client.makefile("rb") as stream:
                data = json.loads(stream.readline(2048))
        if data.get("status") == "已核验":
            if not re.fullmatch("[a-f0-9]{64}", data["sha256"]) or not data["size"] or not data["modified"]:
                raise ValueError
        elif data.get("status") not in ("实验不可用", "文件缺失", "文件为空", "无权读取", "读取期间文件变化", "文件不可用"):
            raise ValueError
        return data
    except (OSError, KeyError, TypeError, AttributeError, ValueError):
        raise HTTPException(503, "核验服务不可用，请稍后重试")


def record_check(db, p, path, result):
    db.execute("INSERT INTO model_checks(project_id,path,result) VALUES(%s,%s,%s)",
               (p["id"], path, Jsonb(result)))


def definition_defaults(run):
    if not run:
        return {}
    item, context = run["item"], run["context"]
    data = item["data"]
    name = context.get("run_name") or item["directory"].rsplit("/", 1)[-1]
    task = data.get("task")
    if not task:
        metrics = item.get("metrics", {}).get("epochs.末轮", {})
        if "metrics/accuracy_top1" in metrics:
            task = "classify"
        elif ("metrics/mAP50(B)" in metrics and "train/box_loss" in metrics
              and "/obb/" not in item["directory"] and not any(k.endswith(("(M)", "(P)")) for k in metrics)):
            task = "detect"
    outputs = {"detect": "检测框、置信度、类别 ID", "classify": "各类别概率",
               "segment": "检测框、置信度、类别 ID、分割掩码", "pose": "检测框、置信度、关键点",
               "obb": "旋转框、置信度、类别 ID"}
    return dict(name=name if len(name) <= 160 else "", task=task, inputs=data.get("imgsz"),
                outputs=outputs.get(task), classes=context.get("classes"))


def reported(run, role):
    hashes = list(run["context"].get(role + "_reports", {}).values())
    hashes.append(run["item"]["parameters"].get(role + " SHA-256（报告值）"))
    if role == "best":
        hashes.append(run["context"].get("best_hash"))
    return sorted({h.lower() for h in hashes if h})


class Fields(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, str_max_length=1000, extra="forbid")
    token: str


class Registration(Fields):
    model_id: int = 0
    name: str = Field(default="", max_length=160)
    task: str = ""
    inputs: str = ""
    outputs: str = ""
    classes: str = ""
    owner: str
    note: str
    framework: str
    architecture: str = ""
    parent: int = 0
    uid: str = ""
    revision: int = 0
    role: str = ""
    expected: str = ""
    snapshot: str = ""
    external: str = ""
    provenance: str = ""
    format: str = ""
    report: str = ""


def register(db, p, form, run, path, result):
    if not form.owner or not form.note or not form.framework or len(path) > 1800:
        raise HTTPException(400, "请核对负责人、框架、变更说明和路径长度")
    key = p["id"]
    if form.parent and version(db, form.parent)["project_id"] != key:
        raise HTTPException(400, "父版本不属于该项目")
    artifact = None
    task = None
    params = {}
    reports = []
    if run:
        data = run["item"]["data"]
        task = data.get("task")
        params = run["context"]
        reports = reported(run, form.role)
        artifact = db.execute("""INSERT INTO artifacts(sha256,bytes) VALUES(%s,%s)
            ON CONFLICT(sha256) DO NOTHING RETURNING id""", (result["sha256"], result["size"])).fetchone()
        if not artifact:
            artifact = db.execute("SELECT id FROM artifacts WHERE sha256=%s", (result["sha256"],)).fetchone()
    else:
        if not path or not form.provenance or not form.format or form.revision or form.expected or form.role:
            raise HTTPException(400, "请填写外部模型来源、路径和格式")
        if form.report:
            if not re.fullmatch("[0-9a-fA-F]{64}", form.report):
                raise HTTPException(400, "报告 SHA-256 格式错误")
            reports = [form.report.lower()]
    if form.model_id:
        model = db.execute("SELECT id,task FROM models WHERE project_id=%s AND id=%s",
                           (key, form.model_id)).fetchone()
        if not model or (task and task != model["task"]):
            raise HTTPException(409, "模型定义与项目或任务不匹配")
    else:
        if not form.name or not (task or form.task):
            raise HTTPException(400, "请填写新模型名称和任务")
        model = db.execute("""INSERT INTO models(project_id,name,task,inputs,outputs,classes)
            VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
            (key, form.name, task or form.task, form.inputs, form.outputs, form.classes)).fetchone()
        if not model:
            raise HTTPException(409, "同名模型已存在，请选择已有模型定义")
    number = db.execute("SELECT coalesce(max(version),0)+1 AS n FROM model_versions WHERE model_id=%s",
                        (model["id"],)).fetchone()["n"]
    card = dict(owner=form.owner, note=form.note, architecture=form.architecture, reports=reports,
                conflict=any(h != result.get("sha256") for h in reports) if run else False,
                original=result, provenance=form.provenance if not run else "",
                context={k: params[k] for k in ("dataset_version","git_commit","reports","initial_weight","resumed") if k in params})
    if not run or form.role != "best" or params.get("best_hash") != result.get("sha256") or card["conflict"]:
        card["context"].pop("reports", None)
    # Manual records have no measured artifact. Serialize them under the project lock.
    if not run and db.execute("""SELECT 1 FROM model_versions WHERE model_id=%s AND path=%s
            AND run_id IS NULL AND card->'reports'=%s""", (model["id"], path, Jsonb(reports))).fetchone():
        raise HTTPException(409, "该来源与文件已登记，请在模型中心查看已有版本")
    created = db.execute("""INSERT INTO model_versions(project_id,model_id,version,parent_id,run_id,revision,
        artifact_id,path,role,format,framework,card) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING RETURNING id""",
        (key, model["id"], number, form.parent or None, form.uid or None, form.revision or None,
         artifact["id"] if artifact else None, path, form.role or "外部", "PT" if run else form.format,
         form.framework, Jsonb(card))).fetchone()
    if not created:
        raise HTTPException(409, "该来源与文件已登记，请在模型中心查看已有版本")
    return created["id"]


def baselines(v, runs):
    if v["verification"] != "已核验" or v["role"] != "best":
        return {}
    candidate = next((r for r in runs if r["item"]["data"]["run_id"] == v["run_id"]
                      and r["revision"] == v["revision"] and r["context"].get("best_hash") == v["sha256"]), None)
    if not candidate:
        return {}
    choices = {}
    for base in runs:
        if base is candidate:
            continue
        comparison = compare.strict_comparison(base, candidate)
        if not comparison["reasons"]:
            uid = base["item"]["data"]["run_id"]
            choices[base["token"] + candidate["token"]] = dict(
                uid=uid, revision=base["revision"], sha256=base["context"]["best_hash"],
                reports=comparison["reports"])
    return choices


class Entry(Fields):
    seq: int
    kind: str
    evidence: str = ""
    state: str = ""
    baseline: str = ""
    service: str = ""
    target: str = ""
    effective: str = ""
    location: str = ""
    source: str = ""
    build: str = ""
    environment: str = ""
    engine: str = ""
    calibration: str = ""


def append(db, v, form, choices, catalog):
    if form.seq != v["seq"]:
        raise HTTPException(409, "版本记录已变化，请刷新")
    if not form.evidence or form.kind not in ("生命周期", "转换产物", "配置引用", "评估记录"):
        raise HTTPException(400, "请填写证据或原因")
    evidence = {"证据": form.evidence}
    state = v["state"]
    if form.kind == "生命周期":
        state = form.state
        if state not in STATES or (state == v["state"] and state != "Production"):
            raise HTTPException(409, "生命周期状态不可用")
        if state in ("Candidate", "Staging"):
            if form.baseline not in choices:
                raise HTTPException(409, "需要与已核验检查点匹配的严格对比")
            evidence["对比"] = choices[form.baseline]
        if state == "Production":
            if v["verification"] != "已核验":
                raise HTTPException(409, f"当前版本核验状态为「{v['verification']}」，无法登记生产使用")
            missing = [label for label, value in (("服务", form.service), ("目标范围", form.target),
                                                   ("生产生效时间", form.effective)) if not value]
            if missing:
                raise HTTPException(409, "请填写" + "、".join(missing))
            try:
                effective = datetime.fromisoformat(form.effective)
            except ValueError:
                raise HTTPException(400, "生产生效时间格式错误，请填写带时区的日期和时间")
            if not effective.tzinfo:
                raise HTTPException(400, "生产生效时间缺少时区")
            if effective > datetime.now(effective.tzinfo):
                raise HTTPException(400, "生产生效时间不能晚于当前时间")
            evidence.update(服务=form.service, 目标=form.target, 生效时间=effective.isoformat())
        evidence.update(原状态=v["state"], 状态=state)
    elif form.kind == "配置引用":
        if not form.service or not form.target:
            raise HTTPException(400, "需要服务和目标")
        evidence.update(服务=form.service, 目标=form.target, 生效状态="待核实")
    elif form.kind == "转换产物":
        if not all((form.location, form.source, form.build, form.environment)):
            raise HTTPException(400, "请补齐产物位置、来源、构建条件和环境")
        if form.engine not in ("其他", "TensorRT", "TensorRT INT8"):
            raise HTTPException(400, "产物类型无效")
        if form.engine != "其他" and not re.fullmatch("[a-fA-F0-9]{64}", form.source):
            raise HTTPException(400, "TensorRT 需提供来源 ONNX SHA-256")
        if form.engine == "TensorRT INT8" and not form.calibration:
            raise HTTPException(400, "INT8 需提供校准依据")
        evidence.update(位置=form.location, 来源=form.source, 构建=form.build, 环境=form.environment,
                        类型=form.engine, 校准=form.calibration)
    if v["state"] == "Archived":
        raise HTTPException(409, "已归档版本只读")
    if form.kind == "生命周期" and state in ("Candidate", "Staging", "Production"):
        p = {"id": v["project_id"], "path": v["root"]}
        result = measure(catalog, p, v["path"])
        record_check(db, p, v["path"], result)
        if result.get("sha256") != v["sha256"]:
            # Commit the failed observation while leaving the lifecycle unchanged.
            return False
    db.execute("INSERT INTO model_events(version_id,kind,evidence) VALUES(%s,%s,%s)",
               (v["id"], form.kind, Jsonb(evidence)))
    db.execute("UPDATE model_versions SET state=%s,seq=seq+1 WHERE id=%s", (state, v["id"]))
    return True
