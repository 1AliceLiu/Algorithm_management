"""Read only references from a verified manifest. Never return image or label bytes."""

import ast
import hashlib
import io
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

import PIL
from fastapi import HTTPException
from PIL import Image, ImageOps


def sha(data):
    return hashlib.sha256(data).hexdigest()


def labels(data, classes, flag):
    lines = data.decode("utf-8-sig").splitlines()
    if not any(line.strip() for line in lines):
        flag("空标待确认")
        return
    boxes = set()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            cid, x, y, w, h = line.split()
            if not cid.isascii() or not cid.isdigit() or int(cid) >= classes:
                flag("类别无效", i)
                continue
            # Compare the original decimal text, including sub-pixel rounding at both edges.
            with localcontext() as ctx:
                ctx.prec = 64
                coords = (x, y, w, h)
                if any(len(v) > 48 or "_" in v for v in coords):
                    raise ValueError
                x, y, w, h = map(Decimal, coords)
                if any(not v.is_finite() or abs(v.adjusted()) > 48 for v in (x, y, w, h)) or min(w, h) <= 0:
                    raise ValueError
                excess = max(w / 2 - x, x + w / 2 - 1, h / 2 - y, y + h / 2 - 1)
                if excess > 0:
                    flag("边界微量越界" if excess <= Decimal("0.000001") else "检测框越界", i)
                box = (int(cid), *(v.normalize() for v in (x, y, w, h)))
            if box in boxes:
                flag("重复框", i)
            boxes.add(box)
        except (ValueError, DecimalException):
            flag("检测框格式错误", i)
    return sha(repr(sorted(boxes)).encode())


def image_features(data, accelerator=None):
    with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as im:
        if im.width * im.height > 20_000_000:
            raise ValueError
        ImageOps.exif_transpose(im, in_place=True)
        rgb = im if im.mode == "RGB" else im.convert("RGB")
        pixels = hashlib.sha256(str(rgb.size).encode())
        raw = rgb.tobytes()
        pixels.update(raw)
        small = accelerator.resize(raw, *rgb.size) if accelerator else None
        if small is None:
            small = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
        bits = sum((small[i] > small[i + 1]) << (i - i // 9) for i in range(72) if i % 9 != 8)
        return dict(pixel=pixels.hexdigest(), dhash=bits, size=rgb.size)


def directory_labels(root):
    def failed(exc):
        raise exc

    result = set()
    for folder, dirs, files, _ in os.fwalk(root, onerror=failed, follow_symlinks=False):
        rel = Path(folder).relative_to(root)
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if any(p in ("labels", "label") for p in rel.parts):
            result.update(str(rel / f) for f in files if f.lower().endswith(".txt") and not f.startswith("."))
        if len(result) > 150000:
            raise ValueError
    return result


def inspect_rows(chunks, grant, raw, classes, read, cache=None, mode="auto", block_size=64):
    from quality_accel import Accelerator

    started = time.monotonic()
    cache = cache or {}
    threads = min(8, max(1, int(os.getenv("QUALITY_THREADS", "4")))) if raw else 1
    # At eight threads the reference scan measured no material gain from shared CUDA.
    if mode == "auto" and threads >= 8:
        mode = "cpu"
    directory = "snapshot" in grant
    detect = grant.get("task", "detect") == "detect"
    prefix = "" if directory else f"{grant['project_id']}/{grant['source_id']}/"
    orphans = directory_labels(raw) if raw and directory and detect else set()
    mapping = "登记映射"
    if directory and raw and detect:
        try:
            yaml = read("data.yaml", 65536, raw).decode("utf-8-sig")
            names = next(s.partition(":")[2].strip() for s in yaml.splitlines() if s.startswith("names:"))
            mapping = "一致" if ast.literal_eval(names) == grant["classes"] else "类别顺序变化"
        except (StopIteration, OSError, HTTPException, SyntaxError, ValueError, RecursionError):
            mapping = "类别待核实"
    used = total = reused_images = reused_labels = 0
    with closing(Accelerator(mode)) as accel, ThreadPoolExecutor(threads) as pool:

        def inspect(row):
            previous = cache.get(str(row["line"]), {})
            size = 0
            image_hit = label_hit = False
            issues = {}

            def flag(kind, line=None):
                lines = issues.setdefault(kind, [])
                if line is not None and len(lines) < 20:
                    lines.append(line)

            item = dict(line=row["line"], key=row["source_key"], issues=issues, full=bool(raw))
            for field, title, cap in (("image", "图片", 12 << 20), ("label", "标注", 512 << 10)):
                if field == "label" and not detect:
                    continue
                ref = row.get(field + "_ref")
                if not ref:
                    flag(title + "缺失")
                    continue
                extensions = (".jpg", ".jpeg", ".png") if field == "image" else (".txt",)
                if (
                    not ref.lower().endswith(extensions)
                    or (not directory and not ref.startswith(field + "s/"))
                    or any(not part or part.startswith(".") for part in ref.split("/"))
                    or any(c in ref for c in "\\:?#@")
                ):
                    flag(title + "路径或格式无效")
                    continue
                if not raw:
                    continue
                try:
                    data = read(prefix + ref, cap, raw)
                    size += len(data)
                    item[field] = sha(data)
                    if grant.get("file_hashes", {}).get(ref, item[field]) != item[field]:
                        flag(title + "摘要不符")
                    if field == "image":
                        if previous.get("image") == item[field] and previous.get("pixel"):
                            item.update({k: previous[k] for k in ("pixel", "dhash", "size")})
                            image_hit = True
                        else:
                            item.update(image_features(data, accel))
                    else:
                        if previous.get("label") == item[field] and "boxes" in previous:
                            item["boxes"] = previous["boxes"]
                            issues.update(previous["label_issues"])
                            label_hit = True
                        else:
                            item["boxes"] = labels(data, classes, flag)
                except FileNotFoundError:
                    flag(title + "缺失")
                except (PermissionError, HTTPException):
                    flag(title + "受限或超限")
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                    flag(title + "不可读或损坏")
            return item, size, image_hit, label_hit

        for chunk in chunks:
            rows = chunk["rows"]
            for offset in range(0, len(rows), block_size):
                part = rows[offset : offset + block_size]
                block = []
                for item, size, image_hit, label_hit in pool.map(inspect, part):
                    used += size
                    reused_images += image_hit
                    reused_labels += label_hit
                    total += 1
                    if used > 64 << 30 or total > 100000:
                        raise ValueError
                    block.append(item)
                orphans.difference_update(row.get("label_ref") for row in part)
                yield dict(rows=block)
    yield dict(
        complete=total,
        orphans=sorted(orphans),
        mapping=mapping if raw else "未核验",
        full=bool(raw),
        orphan_check=bool(raw and directory and detect),
        pillow=PIL.__version__,
        image_rule="rgb-v1",
        label_rule="decimal-v2",
        threads=threads,
        block_size=block_size,
        gpu=accel.used,
        deferred=accel.deferred,
        fallback=accel.reason,
        image_hits=reused_images,
        label_hits=reused_labels,
        seconds=round(time.monotonic() - started, 3),
        bytes=used,
    )
