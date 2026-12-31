"""Emit a metadata-only snapshot. Run as an unprivileged OS user."""
import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOTS = (Path("/home/pzq/projects"), Path("/home/lsb"))
HINTS = ("README.md", ".git", "logs", "debug_sum", "train.py", "pyproject.toml",
         "requirements.txt", "runs", "data", "dataset", "deploy", "Dockerfile",
         "docker-compose.yml", "compose.yaml", "main.py", "tools", "scripts")
INDEX = "experiments/index.csv"


def regular(path):
    return not path.is_symlink() and path.is_file()


def head(project):
    git = project / ".git"
    if git.is_symlink() or not regular(git / "HEAD"):
        return ""
    with (git / "HEAD").open() as f:
        ref = f.read(256).strip()
    if ref.startswith("ref: refs/heads/"):
        path = git
        for part in ref[5:].split("/"):
            if not re.fullmatch(r"[\w.-]+", part) or part in (".", ".."):
                return ""
            path = path / part
            if path.is_symlink():
                return ""
        if not regular(path):
            return ""
        with path.open() as f:
            ref = f.read(128).strip()
    return ref if re.fullmatch("[0-9a-f]{40,64}", ref) else ""


def scan(roots):
    projects = {}
    for root in roots:
        if root.resolve(strict=True) != root:
            raise ValueError("Invalid scan root")
        for p in sorted(root.iterdir()):
            if p.name.startswith(".") or p.name in {"model", "Algorithm_management"}:
                continue
            if p.is_symlink() or not p.is_dir():
                continue
            if p.name == "orc" and (p / "orc").is_dir() and not (p / "orc").is_symlink():
                p = p / "orc"
            hints = [name for name in HINTS if not (p / name).is_symlink() and (p / name).exists()]
            item = projects[str(p)] = dict(hints=hints, rows=None, git="", title="")
            try:
                item["git"] = head(p)
                if "README.md" in hints and regular(p / "README.md"):
                    with (p / "README.md").open(encoding="utf-8-sig") as f:
                        title = f.readline(120).strip()
                        if re.fullmatch(r"# [\w \u4e00-\u9fff（）()/-]{2,80}", title):
                            item["title"] = title[2:]
                if not (p / "experiments").is_symlink() and regular(p / INDEX):
                    hints.append(INDEX)
                    with (p / INDEX).open(encoding="utf-8-sig", newline="") as f:
                        rows = csv.DictReader(f, strict=True)
                        if "run_id" in (rows.fieldnames or []):
                            item["rows"] = sum(1 for _ in rows)
            except (OSError, UnicodeError, csv.Error):
                item["warning"] = "部分元数据无法读取，请复核"
    return projects


if __name__ == "__main__":
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), projects=scan(ROOTS))))
