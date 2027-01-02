"""Read-only dataset scanner. Only the web container can reach this service."""
import csv
import hashlib
import io
import json
import os
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image, __version__ as pillow_version
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

ROOT = Path("/sources")
COLUMNS = "source_key image_ref label_ref camera_id video_id clip_id event_id captured_at frame_no scene parent_key requested_split".split()
CODE = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
Code = Annotated[str, Field(pattern=CODE)]
Text = Annotated[str, Field(min_length=1, max_length=160)]
SHA = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
api = FastAPI(openapi_url=None)


class Grant(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    project_id: int
    revision: int
    dataset: Code
    source_id: Code
    host: Literal["ESGAIserver"]
    manifests: dict[Code, SHA | None] = Field(min_length=1)
    users: list[Code]
    approved_by: Text
    purposes: list[Text] = Field(min_length=1)
    expires: AwareDatetime
    retention: Text
    deletion_owner: Text
    history_checked: bool
    file_hashes: dict[str, SHA] = {}
    transforms: dict[str, Text] = {}


class Directory(BaseModel):
    """Only the offline catalog is accessible. No path here grants access to raw files."""
    model_config = ConfigDict(extra="forbid")
    project_id: int
    project_code: Code
    revision: int
    dataset: Code
    source_id: Code
    host: Literal["ESGAIserver"]
    users: list[Literal["admin"]]
    purposes: list[Literal["目录盘点"]]
    history_checked: Literal[False]
    snapshot: Code
    indexed_at: AwareDatetime
    folder: Text
    task: Literal["detect", "classify", "inventory"]
    classes: list[Text]
    count: int = Field(gt=0)
    links: int
    annotations: dict[str, int]
    splits: dict[str, int]
    docs: list[dict]
    manifests: dict[Code, SHA] = Field(min_length=1)


def read(ref, limit, root=None):
    # Anchor every component to the already opened directory, including the source.
    parts = ref.split("/")
    if any(not part or part.startswith(".") or "\\" in part or ":" in part for part in parts):
        raise ValueError("非法路径")
    fd = os.open(root or ROOT, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts:
            child = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("非独立普通文件")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
        after = os.fstat(fd)
        if (info.st_size, info.st_ctime_ns) != (after.st_size, after.st_ctime_ns):
            raise ValueError("读取中发生变化")
        if len(data) > limit:
            raise HTTPException(413, "文件或批次超限")
        return data
    finally:
        os.close(fd)


@api.get("/sources")
def sources(project_id: int, revision: int):
    grants = []
    for filename, schema in (("sources.json", Grant), ("directories.json", Directory)):
        try:
            grants.extend(TypeAdapter(list[schema]).validate_json(read(filename, 1024 * 1024)))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            raise HTTPException(503, "授权配置不可用")
    active = [g for g in grants if g.project_id == project_id and 0 < g.revision <= revision
              and "admin" in g.users and (isinstance(g, Directory) or g.expires > datetime.now(timezone.utc))]
    if len({g.source_id for g in active}) != len(active):
        raise HTTPException(503, "来源代号冲突")
    return [g.model_dump(mode="json") for g in active]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def subset_index(path):
    # Use directory entries only. This mount does not grant file-quality access.
    files = {}
    def failed(exc):
        raise exc

    for folder, dirs, names, fd in os.fwalk(path, onerror=failed, follow_symlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in names:
            if name.startswith(".") or not name.lower().endswith((".jpg", ".jpeg", ".png", ".txt")):
                continue
            ref = str((Path(folder) / name).relative_to(path))
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or len(ref) > 250
                    or not ref.isprintable() or any(c in ref for c in "\\:?#@")):
                raise ValueError
            files[ref] = (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            if len(files) > 200000:
                raise ValueError
    rows = []
    for ref in sorted(files):
        if ref.lower().endswith(".txt"):
            continue
        parts = list(Path(ref).with_suffix(".txt").parts)
        if len(parts) > 1 and parts[-2] in ("image", "images"):
            parts[-2] = "label" if parts[-2] == "image" else "labels"
        label = "/".join(parts)
        rows.append(dict(line=len(rows)+1, image_ref=ref, label_ref=label if label in files else "",
                         source_key=sha(ref.encode())))
    if not rows or len(rows) > 100000:
        raise ValueError
    return dict(rows=rows, stamp=sha(json.dumps(files, sort_keys=True).encode()))


@api.get("/subset-sources")
def subset_sources(project_id: int, revision: int):
    return [g["source_id"] for g in sources(project_id, revision) if "snapshot" in g
            and (Path("/subset") / str(project_id) / g["source_id"]).is_dir()]


@api.get("/subset")
def subset(project_id: int, revision: int, source_id: Code):
    grant = next((g for g in sources(project_id, revision)
                  if g["source_id"] == source_id and "snapshot" in g), None)
    if not grant:
        raise HTTPException(403, "未授权的子集目录")
    path = Path("/subset") / str(project_id) / source_id
    try:
        if path.is_symlink() or not os.statvfs(path).f_flag & os.ST_RDONLY:
            raise ValueError
        return dict(grant=grant, **subset_index(path))
    except (OSError, ValueError):
        raise HTTPException(422, "子集目录未挂载、为空或已变化")


def manifest(data):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != COLUMNS or b"\0" in data:
        raise ValueError
    rows = []
    line = reader.line_num
    for values in reader:
        if len(rows) >= 200:
            raise HTTPException(413, "清单超过 200 行")
        if len(values) != len(COLUMNS) or any(len(v) > 256 or not v.isprintable() or "://" in v for v in values):
            rows.append(dict(line=line + 1, source_key="", issues=["列数或字段错误"]))
        else:
            rows.append(dict(zip(COLUMNS, values), line=line + 1, issues=[]))
        line = reader.line_num
    if not rows:
        raise ValueError
    return rows


def check_metadata(r, start, end, parents, counts):
    issues = r["issues"]
    key = r["source_key"]
    if not key or key != key.strip() or counts[key] != 1:
        issues.append("样本键缺失或重复")
    if r["requested_split"] not in ("", "train", "val", "test"):
        issues.append("集合无效")
    if any(r[k] for k in ("video_id", "clip_id", "frame_no")):
        if not (r["camera_id"].strip() and r["video_id"].strip() and r["clip_id"].strip()
                and r["frame_no"].isascii() and r["frame_no"].isdigit()):
            issues.append("视频定位不完整")
    elif not (r["camera_id"].strip() or r["event_id"].strip()):
        issues.append("来源单元缺失")
    try:
        if not start <= datetime.fromisoformat(r["captured_at"]) <= end:
            issues.append("采集时间越界")
    except (ValueError, TypeError):
        issues.append("采集时间或时区无效")
    seen = {key}
    parent = r["parent_key"]
    while parent:
        if counts[parent] != 1 or parent in seen:
            issues.append("父样本缺失、重复或循环")
            break
        seen.add(parent)
        parent = parents[parent]


def directory_parts(grant, offset, limit):
    """Validate the complete snapshot even when returning only a preview window."""
    root = f"{grant['snapshot']}/{grant['project_id']}/{grant['source_id']}/"
    total = 0
    seen = set()
    for part, expected in sorted(grant["manifests"].items()):
        try:
            data = read(root + part + ".csv", 512 * 1024)
            if sha(data) != expected:
                raise HTTPException(409, "来源清单摘要不符")
            rows = manifest(data)
        except (OSError, ValueError, csv.Error):
            raise HTTPException(422, "来源清单不可读或格式错误")
        for i, row in enumerate(rows, total + 1):
            key = row["source_key"]
            if row["issues"] or not key or key in seen or i > grant["count"]:
                raise HTTPException(422, f"目录索引第 {i} 行无效或重复")
            seen.add(key)
            row.update(origin=part, origin_line=row["line"], line=i, outcome="隔离", quarantine="目录索引 · 待核实")
        start = total
        total += len(rows)
        if limit:
            rows = rows[max(0, offset - start):max(0, offset + limit - start)]
        yield dict(part=part, sha256=expected, processed=total, rows=rows)
    if total != grant["count"]:
        raise HTTPException(409, "目录总行数与索引不符")


@api.get("/directory")
def directory(project_id: int, revision: int, dataset: str, source_id: str, purpose: str,
              offset: int = 0, limit: int = 0):
    grant = next((g for g in sources(project_id, revision) if "snapshot" in g
                  and g["source_id"] == source_id and g["dataset"] == dataset), None)
    if not grant or purpose not in grant["purposes"]:
        raise HTTPException(403, "目录来源未授权")

    def stream():
        try:
            for chunk in directory_parts(grant, offset, limit):
                yield json.dumps(chunk, ensure_ascii=False) + "\n"
            yield json.dumps({"complete": grant["count"]}) + "\n"
        except HTTPException as exc:
            yield json.dumps({"error": exc.detail, "status": exc.status_code}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@api.get("/scan")
def scan(project_id: int, revision: int, dataset: str, source_id: str, manifest_id: str,
         purpose: str, start: AwareDatetime, end: AwareDatetime):
    grant = next((g for g in sources(project_id, revision)
                  if g["source_id"] == source_id and g["dataset"] == dataset), None)
    if not grant or "snapshot" in grant or manifest_id not in grant["manifests"] or purpose not in grant["purposes"]:
        raise HTTPException(403, "来源、清单或用途未授权")
    root = f"{project_id}/{source_id}/"
    try:
        data = read(root + manifest_id + ".csv", 512 * 1024)
        expected = grant["manifests"][manifest_id]
        if expected and sha(data) != expected:
            raise HTTPException(409, "清单摘要不符")
        rows = manifest(data)
    except (OSError, ValueError, csv.Error):
        raise HTTPException(422, "清单不可读、为空或格式错误")
    counts = Counter(r["source_key"] for r in rows)
    parents = {r["source_key"]: r.get("parent_key") for r in rows}
    budget = 128 * 1024 * 1024
    pixels = 0
    for r in rows:
        if not grant["history_checked"]:
            r["quarantine"] = "历史测试覆盖待核实"
        if r["issues"]:
            continue
        check_metadata(r, start, end, parents, counts)
        if r["parent_key"]:
            r["transform"] = grant["transforms"].get(r["source_key"])
            if not r["transform"]:
                r["issues"].append("缺少变换记录")
        for field, title, folder, suffixes, limit in (
            ("image", "图片", "images/", (".jpg", ".jpeg", ".png"), 12 * 1024 * 1024),
            ("label", "标注", "labels/", (".txt",), 512 * 1024),
        ):
            ref = r[field + "_ref"]
            if not ref:
                r["issues"].append(title + "缺失")
                continue
            if (not ref.startswith(folder) or not ref.lower().endswith(suffixes)
                    or any(not part or part.startswith(".") for part in ref.split("/"))
                    or any(c in ref for c in "\\:?#@")):
                r["issues"].append(title + "路径或格式无效")
                r[field + "_ref"] = ""
                continue
            if r.get("quarantine"):
                continue
            try:
                raw = read(root + ref, min(limit, budget))
            except FileNotFoundError:
                r["issues"].append(title + "缺失")
                continue
            except (ValueError, OSError):
                r["issues"].append(title + "路径受限或不可读")
                continue
            budget -= len(raw)
            r[field] = {"sha256": sha(raw), "bytes": len(raw)}
            if ref in grant["file_hashes"] and grant["file_hashes"][ref] != r[field]["sha256"]:
                r["issues"].append(title + "摘要不符")
            if field == "image":
                try:
                    with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as image:
                        size = image.width * image.height
                        pixels += size
                        if size > 20_000_000 or pixels > 300_000_000:
                            raise HTTPException(413, "解码像素超限")
                        image.load()
                        r["image"]["size"] = list(image.size)
                except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
                    r["issues"].append("图片解码失败")
            elif not raw.strip():
                r["label"]["empty"] = True
    by_key = {r["source_key"]: r for r in rows}
    for r in rows:
        parent = r.get("parent_key")
        while parent and not r["issues"]:
            if by_key[parent]["issues"]:
                r["issues"].append("父样本异常")
                break
            parent = parents[parent]
    return dict(grant=grant, manifest_sha256=sha(data), rows=rows)


@api.get("/quality")
@api.post("/quality")
def quality(project_id: int, revision: int, dataset: str, source_id: str, purpose: str,
            grant_hash: str, manifest_id: str, checksum: str, classes: int,
            mode: Literal["cpu","auto","gpu"]="auto", cache: dict = Body(default_factory=dict)):
    from quality_scan import inspect_rows

    grant = next((g for g in sources(project_id, revision)
                  if g["source_id"] == source_id and g["dataset"] == dataset), None)
    if not grant or purpose not in grant["purposes"] or sha(json.dumps(grant, sort_keys=True).encode()) != grant_hash:
        raise HTTPException(403, "质检来源授权已变化")
    raw = None
    if "snapshot" in grant:
        if manifest_id != "all" or sha(json.dumps(grant["manifests"], sort_keys=True).encode()) != checksum:
            raise HTTPException(409, "批次清单已变化")
        path = Path("/quality") / str(project_id) / source_id / grant_hash
        if path.is_dir() and os.statvfs(path).f_flag & os.ST_RDONLY:
            raw = path
        chunks = directory_parts(grant, 0, 0)
    else:
        if manifest_id not in grant["manifests"] or grant["manifests"][manifest_id] not in (None, checksum):
            raise HTTPException(403, "清单未授权")
        prefix = f"{project_id}/{source_id}/"
        data = read(prefix + manifest_id + ".csv", 512 * 1024)
        if sha(data) != checksum:
            raise HTTPException(409, "批次清单已变化")
        chunks = [{"rows": manifest(data)}]
        if grant["history_checked"]:
            raw = ROOT

    prior = cache.get("rows", {}) if raw else {}
    if cache.get("pillow") != pillow_version:
        for item in prior.values():
            item.pop("image", None)

    def stream():
        try:
            for result in inspect_rows(chunks, grant, raw, classes, read, prior, mode):
                yield json.dumps(result, ensure_ascii=False) + "\n"
        except (HTTPException, OSError, ValueError):
            yield json.dumps({"error": "清单、文件或处理预算异常"}) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
