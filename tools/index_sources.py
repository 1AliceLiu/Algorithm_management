"""Build a metadata-only, immutable directory snapshot as an unprivileged host user."""
import csv
import hashlib
import io
import json
import os
import re
import runpy
import stat
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

regular_file = runpy.run_path(str(Path(__file__).with_name("collect.py")))["regular_file"]
FIELDS = "source_key image_ref label_ref camera_id video_id clip_id event_id captured_at frame_no scene parent_key requested_split"
IMAGE = (".jpg", ".jpeg", ".png")
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def metadata(root, ref, limit=262144):
    with regular_file(root, ref) as fd:
        if os.fstat(fd).st_nlink != 1:
            raise ValueError("元数据存在硬链接")
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("元数据超限")
    return data


def notes(root, refs):
    result = []
    for ref in sorted(refs):
        data = metadata(root, ref)
        dated, changes = [], []
        for line in data.decode("utf-8-sig", "replace").splitlines():
            line = line.strip().replace("**", "").replace(chr(96), "")
            if not re.search(r"20\d\d[-年]|20\d{6}|划分|清洗|合并|变更|版本|新增|回放|替换|修订|清理|移入|移除|补充|处理时间|处理内容|用途：|以 train\.txt", line):
                continue
            if line.startswith(("|", "├", "│", "└")) or re.search(
                    r"(?i)(://|@|\\|/home/|password|token|secret|密钥|账号|密码|[0-9]{1,3}(\.[0-9]{1,3}){3})", line):
                continue
            title = line.lstrip("#> -").strip()
            if title and len(title) <= 250:
                target = dated if re.search(r"20\d\d[-年]\d{1,2}", title) else changes
                target.append(title)
        result.append(dict(path=root.name + "/" + ref, sha256=sha(data), changes=(dated + changes)[:12]))
    return result


def classes(root, files):
    for ref in ("data.yaml", "helm.yaml", "classes.txt"):
        if ref not in files:
            continue
        raw = metadata(root, ref, 65536).decode("utf-8-sig")
        names = raw.splitlines() if ref.endswith(".txt") else yaml.safe_load(raw).get("names")
        if isinstance(names, dict):
            names = [names[i] for i in range(len(names))]
        if isinstance(names, list) and all(isinstance(n, str) and 0 < len(n) <= 100 and n.isprintable() for n in names):
            if len(set(names)) == len(names):
                return names
    groups = [k for k in ("B", "C", "D") if k + "/data.yaml" in files]
    if groups:
        sub = [classes(root / k, {"data.yaml"}) for k in groups]
        if all(names == sub[0] for names in sub):
            return sub[0]
    return []


def inventory(root):
    files = set()
    links = 0
    def fail(error):
        raise error

    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for folder, dirs, names, dirfd in os.fwalk(".", dir_fd=fd, onerror=fail):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in names:
                if name.startswith("."):
                    continue
                rel = (Path(folder) / name).as_posix()
                info = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode) or info.st_nlink != 1:
                    links += name.lower().endswith(IMAGE)
                elif stat.S_ISREG(info.st_mode):
                    files.add(rel)
    finally:
        os.close(fd)
    return files, links


def splits(root, files, images):
    # Only assign a split when the version explicitly selects its three manifests.
    if "data.split.yaml" not in files:
        return {}
    cfg = yaml.safe_load(metadata(root, "data.split.yaml", 65536))
    mapping = {}
    for split in ("train", "val", "test"):
        ref = cfg[split].removeprefix("./")
        if ref not in files or "/" in ref or not ref.endswith(".txt"):
            raise ValueError("无效划分清单")
        for line in metadata(root, ref, 8388608).decode("utf-8-sig").splitlines():
            key = line.strip().removeprefix("./")
            if key not in images or key in mapping:
                raise ValueError("清单重复或与目录不一致")
            mapping[key] = split
    return mapping


def pair(image, files):
    stem = Path(image).with_suffix("")
    parts = list(stem.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] in ("images", "image"):
            parts[i] = "labels" if parts[i] == "images" else "label"
            break
    candidates = ["/".join(parts) + ".txt"]
    if "/" not in image:
        candidates.append("labels/" + stem.name + ".txt")
    candidates.append(str(stem) + ".json")
    for ref in candidates:
        if ref in files:
            return ref
    return ""


def source(project, root, folder, output, index_time, common):
    files, links = inventory(root)
    images = {f for f in files if f.lower().endswith(IMAGE)}
    if not images:
        return
    if any(len(f) > 250 or not f.isprintable() or re.search(r"[\\:?#@]", f) for f in images):
        raise ValueError("图片引用无效")
    names = classes(root, files)
    task = "detect" if names else "inventory"
    if project["code"] == "ppeVest" and root.name in ("new_traindata", "NoSuit_cls_clean_aug_split"):
        task = "classify"
    sid = re.sub("[^A-Za-z0-9_.-]", "-", folder.replace("/", "--"))[:50] + "-" + sha(folder.encode())[:8]
    ds = "dir-" + task + ("-" + sha(json.dumps(names).encode())[:8] if names else "")
    base = output / str(project["id"]) / sid
    base.mkdir(parents=True)
    mapping = splits(root, files, images)
    manifests = {}
    kinds = Counter()
    ordered = sorted(images)
    for offset in range(0, len(ordered), 200):
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=FIELDS.split())
        writer.writeheader()
        for image in ordered[offset:offset + 200]:
            label = pair(image, files)
            kinds[Path(label).suffix or "unpaired"] += 1
            writer.writerow(dict(source_key=sha(image.encode()), image_ref=image, label_ref=label,
                                 requested_split=mapping.get(image, "")))
        data = buf.getvalue().encode()
        manifest = f"part-{offset // 200 + 1:04}"
        (base / (manifest + ".csv")).write_bytes(data)
        manifests[manifest] = sha(data)
    docs = notes(root, [f for f in files if Path(f).name.lower().startswith("readme")
                        and Path(f).suffix.lower() in (".txt", ".md", "")])
    return dict(project_id=project["id"], revision=project["revision"], dataset=ds, source_id=sid,
                host=project["host"], manifests=manifests, users=["admin"], history_checked=False,
                purposes=["目录盘点"], snapshot=output.name, indexed_at=index_time, folder=folder,
                project_code=project["code"], task=task, classes=names, count=len(images), links=links,
                annotations=dict(kinds), splits=dict(Counter(mapping.values())), docs=common + docs)


def discover(project, output, now, extra=()):
    path = Path(project["path"])
    if path.resolve(strict=True) != path or path.parent not in (Path("/home/pzq/projects"), Path("/home/lsb")):
        raise ValueError("项目根目录无效")
    for root in sorted(path.iterdir()):
        if root.name.startswith(".") or root.is_symlink() or not root.is_dir():
            continue
        if "data" not in root.name.lower() and (project["code"], root.name) not in extra:
            continue
        if not os.access(root, os.R_OK | os.X_OK):
            print(project["code"], root.name, "无目录读取权限")
            continue
        children = [f for f in sorted(root.iterdir()) if not f.is_symlink() and not f.name.startswith(".")]
        if any(f.name in ("images", "labels", "data.yaml") or f.name.lower().endswith(IMAGE) for f in children):
            groups, common = [root], []
        else:
            groups = [f for f in children if f.is_dir()]
            common = notes(root, [f.name for f in children if f.name.lower().startswith("readme")
                                  and f.suffix.lower() in (".md", ".txt", "") and f.is_file()])
        for group in groups:
            record = source(project, group, str(group.relative_to(path)), output, now, common)
            if record:
                yield record


if __name__ == "__main__":
    output = Path(sys.argv[1])
    if os.geteuid() == 0 or not SAFE.fullmatch(output.name) or any(output.iterdir()):
        raise SystemExit("仅允许非特权用户和空的快照目录")
    extra = set()
    for arg in sys.argv[2:]:
        code, folder = arg.split("/")
        if not SAFE.fullmatch(folder) or not SAFE.fullmatch(code):
            raise ValueError("例外目录无效")
        extra.add((code, folder))
    catalog = json.loads(Path("runtime/projects.json").read_text())["projects"]
    now = datetime.now(timezone.utc).isoformat()
    records = []
    for project in json.load(sys.stdin):
        if project["status"] in ("待登记", "已归档") or project["host"] != "ESGAIserver":
            continue
        if project["path"] not in catalog:
            raise ValueError("项目不在扫描清单")
        rows = list(discover(project, output, now, extra))
        records.extend(rows)
        print(project["code"], len(rows), sum(r["count"] for r in rows), sum(r["links"] for r in rows))
    if not records:
        raise ValueError("无可用来源")
    with (output / "index.json").open("x", encoding="utf8") as f:
        json.dump(records, f, ensure_ascii=False)
