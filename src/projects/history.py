"""P0.2: append-only run revisions and import receipts."""
from collections import Counter
import hashlib
import json

from fastapi import HTTPException
from psycopg.types.json import Jsonb

STATES = {
    "locked_baseline_eval_completed": ("基线", "基线已评估"),
    "evaluated_on_fixed_independent_test": ("已完成", "独立测试完成"),
    "completed_training_not_yet_evaluated_on_independent_test": ("已完成", "待独立测试"),
    "lr_ablation_completed_old_scene_evaluated_test_not_evaluated": ("已完成", "部分评估完成"),
    "completed": ("已完成", "待核实"),
}
ACTIONS = ("新增", "更新", "跳过", "冲突", "异常")


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS import_jobs(
        id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        project_id bigint NOT NULL REFERENCES projects(id),
        created_at timestamptz NOT NULL DEFAULT now(),
        source_hash text NOT NULL, receipt jsonb NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS runs(
        project_id bigint NOT NULL REFERENCES projects(id), run_id text NOT NULL,
        revision integer NOT NULL, batch_id bigint NOT NULL REFERENCES import_jobs(id),
        payload jsonb NOT NULL, PRIMARY KEY(project_id,run_id,revision))""")


def classify(row, previous):
    if not previous:
        return "新增", "首次登记"
    # Moving a row in the supplemental CSV does not change its experiment.
    if dict(previous, data=dict(previous["data"], index_line=None)) == dict(
            row, data=dict(row["data"], index_line=None)):
        return "跳过", "内容相同"
    for key in ("model", "dataset", "epochs", "lr0", "freeze", "device", "config", "task", "group", "date"):
        old = previous["data"].get(key)
        if old and old != row["data"].get(key):
            return "冲突", f"{key} 发生变化，请人工核对"
    for key, info in previous["files"].items():
        new = row["files"].get(key, {})
        if info["state"] == "可读" and new.get("state") != "可读":
            return "冲突", f"{key} 原有证据不可用"
        if key == "config" and info.get("sha256") and info["sha256"] != new.get("sha256"):
            return "冲突", "配置文件内容变化"
    for name, image in previous.get("figures", {}).items():
        if image.get("digest") and not row.get("figures", {}).get(name, {}).get("digest"):
            return "冲突", f"{name} 原有图表不可用"
    for key, value in previous["parameters"].items():
        if "SHA-256" in key and value != row["parameters"].get(key):
            return "冲突", "权重报告摘要变化，请核对产物版本"
    return "更新", "保存新修订，保留旧记录"


def visible_dirs(source):
    return {row["directory"] for row in source.get("rows", []) if row.get("directory")}


def canonical(payload):
    """Map verified copies back to their runs/ source without modifying stored revisions."""
    old = payload.get("directory", "")
    source = payload.get("original", "")
    if (not old.startswith("run/detect/") or not source.startswith("runs/")
            or any(not part or part.startswith(".") for part in source.split("/"))):
        return payload
    result = dict(payload, directory=source)
    del result["original"]
    result["data"] = dict(payload["data"], config=source + "/args.yaml")
    result["files"] = {
        key: dict(info, path=source + info["path"][len(old):]) if info["path"].startswith(old + "/") else info
        for key, info in payload["files"].items()
    }
    return result


def latest(db, project):
    return {r["run_id"]: dict(r, payload=canonical(r["payload"])) for r in db.execute(
        """SELECT DISTINCT ON (run_id) run_id,revision,payload FROM runs
           WHERE project_id=%s ORDER BY run_id,revision DESC""", (project["id"],))}


def preview(db, project, source, *, current=None):
    if current is None:
        current = latest(db, project)
    aliases = {}
    for key, record in current.items():
        directory = record["payload"].get("directory")
        if directory and key != directory:
            aliases.setdefault(directory, []).append(key)
    rows = source["rows"]
    counts = Counter(r["data"]["run_id"] for r in rows if "data" in r)
    plan = []
    changes = []
    for item in rows:
        line = item["line"]
        data = item.get("data", {})
        uid = data.get("run_id", "")
        training = evaluation = ""
        matches = aliases.get(uid, [])
        index_id = matches[0] if matches else data.get("index_id")
        legacy = current.get(index_id)
        ambiguous = len(matches) > 1
        if legacy and index_id != uid:
            old_dir = legacy["payload"].get("directory")
            if index_id in counts or uid in current or not old_dir or old_dir not in (uid, item.get("original")):
                ambiguous = True
            else:
                uid = index_id
                data = dict(data, run_id=uid)
        old = current.get(uid, {})
        version = old.get("revision", 0)
        if "error" in item:
            action, reason = "异常", item["error"]
            payload = {}
        else:
            status = data["status"]
            training, evaluation = STATES.get(status, ("待核实", "待核实"))
            if status.startswith("stopped_after_"):
                training = "已停止"
            payload = dict(item, data=data, training=training, evaluation=evaluation)
            del payload["line"]
            if item.get("conflict"):
                action, reason = "冲突", item["conflict"]
            elif ambiguous or counts[item["data"]["run_id"]] > 1:
                action, reason = "冲突", "运行编号重复或与旧目录不一致"
            else:
                action, reason = classify(payload, old.get("payload"))
            if action in ("新增", "更新"):
                changes.append((uid, version + 1, payload))
        plan.append(dict(line=line, uid=uid, action=action, reason=reason, version=version,
                         training=training, evaluation=evaluation))
    digest = hashlib.sha256(json.dumps([project["id"], project["revision"], source, plan],
                                       sort_keys=True).encode()).hexdigest()
    return dict(plan=plan, changes=changes, digest=digest,
                counts={k: sum(p["action"] == k for p in plan) for k in ACTIONS})


def confirm(db, project, source, digest, *, only_uid=None):
    result = preview(db, project, source)
    if digest is not None and digest != result["digest"]:
        raise HTTPException(409, "快照、项目或运行记录已更新，请重新预览")
    if only_uid is not None:
        selected = [p for p in result["plan"] if p["uid"] == only_uid and p["action"] in ("新增", "更新")]
        changes = [r for r in result["changes"] if r[0] == only_uid]
        if len(selected) != 1 or len(changes) != 1:
            raise HTTPException(409, "实验已变化，请重新选择")
        result.update(plan=selected, changes=changes,
                      counts={k: int(k == selected[0]["action"]) for k in ACTIONS})
    if not result["changes"]:
        return None
    receipt = dict(plan=result["plan"], counts=result["counts"])
    job = db.execute("""INSERT INTO import_jobs(project_id,source_hash,receipt)
                         VALUES (%s,%s,%s) RETURNING id""",
                     (project["id"], source["sha256"], Jsonb(receipt))).fetchone()
    for uid, revision, payload in result["changes"]:
        db.execute("""INSERT INTO runs(project_id,run_id,revision,batch_id,payload)
                       VALUES (%s,%s,%s,%s,%s)""",
                   (project["id"], uid, revision, job["id"], Jsonb(payload)))
    return job["id"]
