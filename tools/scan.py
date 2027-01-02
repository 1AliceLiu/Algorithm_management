"""Emit a metadata-only snapshot. Run as an unprivileged OS user."""
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

ROOTS = (Path("/home/pzq/projects"), Path("/home/lsb"))
HINTS = ("README.md", ".git", "logs", "debug_sum", "train.py", "pyproject.toml",
         "requirements.txt", "run", "runs", "data", "dataset", "deploy", "Dockerfile",
         "docker-compose.yml", "compose.yaml", "main.py", "tools", "scripts")
BASE = "runs"


def regular(path):
    return not path.is_symlink() and path.is_file()


def experiments(root):
    base = root / BASE
    if base.resolve(strict=True) != base or not base.is_dir():
        raise ValueError("Invalid runs root")
    def fail(error):
        raise error

    found = []
    for parent, dirs, files in os.walk(base, onerror=fail):
        dirs[:] = [d for d in dirs if not d.startswith(".") and not (Path(parent) / d).is_symlink()]
        if Path(parent) == base:
            continue
        if "results.png" in files and regular(Path(parent) / "results.png"):
            found.append(str(Path(parent).relative_to(root)))
    return found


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
                base = p / BASE
                if base.is_dir() and base.resolve(strict=True) == base:
                    item["rows"] = len(experiments(p))
            except (OSError, UnicodeError, ValueError, RuntimeError):
                item["warning"] = "部分元数据无法读取，请复核"
    return projects


if __name__ == "__main__":
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), projects=scan(ROOTS))))
