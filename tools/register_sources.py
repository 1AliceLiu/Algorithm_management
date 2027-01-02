"""Run inside the web container. Review the plan digest before passing --apply DIGEST."""
import json
import sys

from psycopg.types.json import Jsonb

from src.projects.app import connect
from src.projects.datasets import digest, worker


def register(db, snapshot, expected):
    plans = []
    projects = db.execute("""SELECT * FROM projects WHERE status NOT IN ('待登记','已归档')
                             ORDER BY id""" + (" FOR UPDATE" if expected else "")).fetchall()
    for p in projects:
        for g in worker("sources", p):
            if g.get("snapshot") != snapshot:
                continue
            if g["project_code"] != p["code"] or g["revision"] != p["revision"] or g["history_checked"]:
                raise ValueError("项目或来源状态有变")
            plans.append((p["id"], p["owner"], g))
    key = digest(plans)
    print("plan", key, "sources", len(plans), "images", sum(g["count"] for _, _, g in plans))
    if not plans or (expected and key != expected):
        raise ValueError("空计划或快照不匹配")
    for pid, owner, g in plans:
        row = db.execute("SELECT * FROM datasets WHERE project_id=%s AND code=%s", (pid, g["dataset"])).fetchone()
        if row and (row["classes"] != g["classes"] or row["task"] != g["task"]):
            raise ValueError("类别或任务冲突")
        current = db.execute("SELECT * FROM dataset_sources WHERE project_id=%s AND source_id=%s",
                             (pid, g["source_id"])).fetchone()
        if current and (not row or current["dataset_id"] != row["id"] or
                        current["permission"].get("folder") != g["folder"]):
            raise ValueError("来源冲突或已撤销")
        action = "新增" if not current else "复用" if current["permission"] == g else "更新"
        print(pid, g["dataset"], g["folder"], g["count"], action)
        if not expected or action == "复用":
            continue
        if not row:
            row = db.execute("""INSERT INTO datasets(project_id,code,task,owner,classes,class_version,negative_policy)
                VALUES(%s,%s,%s,%s,%s,%s,'待核实') RETURNING id""",
                (pid, g["dataset"], g["task"], owner, Jsonb(g["classes"]),
                 digest(g["classes"])[:12] if g["classes"] else "待核实")).fetchone()
        db.execute("""INSERT INTO dataset_sources(project_id,dataset_id,source_id,permission)
                      VALUES(%s,%s,%s,%s) ON CONFLICT(project_id,source_id)
                      DO UPDATE SET permission=excluded.permission,registered_at=now()""",
                   (pid, row["id"], g["source_id"], Jsonb(g)))


if __name__ == "__main__":
    if len(sys.argv) != 2 and not (len(sys.argv) == 4 and sys.argv[2] == "--apply"):
        raise SystemExit("SNAPSHOT [--apply DIGEST]")
    with connect() as connection:
        register(connection, sys.argv[1], sys.argv[3] if len(sys.argv) == 4 else None)
