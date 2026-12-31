"""Discover experiments only under run/detect. Indexes are optional evidence."""
import csv
import hashlib
import io
import json
import math
import os
import re
import stat
import tempfile
import yaml
from datetime import datetime, timezone
from pathlib import Path

BASE = "run/detect"
MIGRATED = {}
COLUMNS = "run_id group task date model data dataset epochs lr0 freeze device status metrics_summary config summary results log weights".split()
INDEX = "experiments/index.csv"
LIMIT = 4 * 1024 * 1024
PLOTS = ("labels.jpg", "results.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxPR_curve.png",
         "BoxR_curve.png", "confusion_matrix.png", "confusion_matrix_normalized.png")


def read(root, name, content=False):
    path = (root / name).relative_to(root)
    if not path.parts or any(part.startswith(".") for part in path.parts):
        raise ValueError("非法引用")
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts:
            child = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            os.close(fd)
            fd = child
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("非常规文件")
        if content:
            with os.fdopen(fd, "rb", closefd=False) as f:
                raw = f.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise ValueError("文件超限")
            return raw
    finally:
        os.close(fd)


def safe(value):
    return (isinstance(value, str) and len(value) <= 2048 and value.isprintable()
            and not re.search(r"(?i)://|password|secret|token\s*[:=]|api_key|private.key|bearer ", value))


def numbers(obj):
    return {k: v for k, v in obj.items() if safe(k) and re.fullmatch(r"[\w./(): -]{1,100}", k)
            and isinstance(v, (int, float)) and math.isfinite(v)}


def local_path(root, value):
    for prefix in ("/workspace/", f"/workspaces/{root.name}/"):
        if value.startswith(prefix):
            return str(root / value[len(prefix):])
    return value


def split_paths(root, record, directory):
    paths = {}
    try:
        config = record["dataset"]
        if directory:
            try:
                args = yaml.safe_load(read(root, directory + "/args.yaml", True))
                config = args.get("data") or config
            except FileNotFoundError:
                pass
        if not safe(config):
            return paths
        if not config.endswith((".yaml", ".yml")):
            config += "/data.yaml"
        config = local_path(root, config)
        if not (root / config).is_relative_to(root) or ".." in Path(config).parts:
            return paths
        paths["配置"] = str(root / config)
        doc = yaml.safe_load(read(root, config, True))
        base = root / local_path(root, str(doc.get("path") or Path(config).parent))
        for key, label in (("train", "训练集"), ("val", "验证集"), ("test", "配置测试集")):
            value = doc.get(key)
            if safe(value) and value and safe(str(base)):
                target = base / local_path(root, value)
                if value.startswith("../") and base.is_relative_to(root) and ".." not in base.parts:
                    if not target.exists() and (base / value[3:]).is_dir():
                        target = base / value[3:]
                if target.is_relative_to(root) and ".." not in target.parts:
                    paths[label] = str(target)
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError, RecursionError):
        paths["配置状态"] = "配置无法读取，划分待核实"
    return paths


BATCHES = tuple(f"train_batch{i}.jpg" for i in range(3)) + tuple(
    f"val_batch{i}_{kind}.jpg" for i in range(3) for kind in ("labels", "pred"))


def plots(root, directory, cache, names=PLOTS):
    figures = {}
    for name in names:
        try:
            raw = read(root, directory + "/" + name, True)
            if not raw.startswith(b"\xff\xd8\xff" if name.endswith(".jpg") else b"\x89PNG\r\n\x1a\n"):
                raise ValueError
        except FileNotFoundError:
            figures[name] = {"state": "不存在"}
        except PermissionError:
            figures[name] = {"state": "无权读取"}
        except (OSError, ValueError):
            figures[name] = {"state": "未核验"}
        else:
            digest = hashlib.sha256(raw).hexdigest()
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                tmp.write(raw)
            os.replace(tmp.name, cache / digest)
            figures[name] = {"state": "可读", "digest": digest}
    return figures


def evidence(root, record, directory, cache):
    files, metrics, params = {}, {}, {}
    scenes = {}
    refs = {k: record[k] for k in ("summary", "config", "results", "log", "weights") if record.get(k)}
    refs.update(best=directory + "/weights/best.pt", last=directory + "/weights/last.pt",
                curve=directory + "/results.png", epochs=directory + "/results.csv")
    if (root / directory / "test_metrics.json").is_file():
        refs["test"] = directory + "/test_metrics.json"
    for key in ("summary", "results", "test", "config", "log", "weights", "best", "last", "curve", "epochs"):
        name = refs.get(key)
        if not name:
            continue
        if not safe(name) or (Path(name).is_absolute() and not Path(name).is_relative_to(root)) or any(
                part.startswith(".") for part in Path(name).parts):
            return {"error": "引用不安全，请核对来源"}
        info = files[key] = {"path": name}
        try:
            if key in ("summary", "results", "test", "epochs", "config"):
                if not re.fullmatch(r"(?:experiments|runs?|config[s]?)/.+\.(json|csv|yaml|yml)", name.removeprefix(str(root) + "/")):
                    raise ValueError
                raw = read(root, name, True)
                info["sha256"] = hashlib.sha256(raw).hexdigest()
                if name.endswith(".json"):
                    doc = json.loads(raw)
                    source_id = doc.get("experiment_id") or doc.get("run_id")
                    if source_id and source_id != record.get("index_id", record["run_id"]):
                        return {"error": "报告编号与索引不一致，请人工核对"}
                    if doc.get("experiment_id") and re.fullmatch(r"[\w.-]+", doc.get("run_id", "")):
                        info["native_run"] = doc["run_id"]
                    train = doc.get("training", doc)
                    for field in ("configured_epochs", "epochs_completed", "best_epoch"):
                        if isinstance(train.get(field), int):
                            params[field] = train[field]
                    for group, source in (("metrics", doc), ("best_val", doc), ("best_epoch_metrics", train),
                                          ("finetuned", doc.get("evaluation", {}))):
                        values = numbers(source.get(group, {}))
                        if group == "metrics":
                            for field, value in source.get(group, {}).items():
                                if safe(field) and value is None:
                                    values[field] = None
                                if field in ("old_scene_per_class", "new_scene_per_class") and isinstance(value, dict):
                                    for label, scores in value.items():
                                        if safe(label) and isinstance(scores, dict):
                                            for metric, score in numbers(scores).items():
                                                values[f"{field}.{label}.{metric}"] = score
                        if values:
                            metrics[key + "." + group] = values
                    if key == "results":
                        metrics["results"] = numbers(doc)
                        if root == Path("/home/pzq/projects/helmet"):
                            lists = root / "experiments/20261222-085142-finetune-plan-run-001/test_lists"
                            if doc.get("test_lists_manifest") == str(lists / "manifest.json"):
                                scenes["new_scene"] = str(lists / "new_test.csv")
                            if "new_scene" in scenes or (name.startswith("experiments/lr_ablation_20261223/") and "old_scene_mAP50" in doc):
                                scenes["old_scene"] = str(root / "data/helm-finetune-v6/images/val")
                                scenes["清单目录"] = str(lists)
                    if key == "test" and isinstance(doc.get("weights"), str):
                        if output_dir(root, doc["weights"]) != directory:
                            return {"error": "测试报告权重不匹配"}
                        metrics["test.overall"] = numbers(doc.get("overall", {}))
                        weights = {}
                    else:
                        weights = doc.get("weights", {})
                    for label in ("best", "last"):
                        weight = weights.get(label)
                        if isinstance(weight, str):
                            if output_dir(root, weight) != directory:
                                return {"error": "权重与运行目录不一致"}
                            digest = doc["weights"].get(label + "_sha256")
                            if isinstance(digest, str) and re.fullmatch("[a-fA-F0-9]{64}", digest):
                                params[label + " SHA-256（报告值）"] = digest
                    if doc.get("run_dir") and output_dir(root, doc["run_dir"]) != directory:
                        return {"error": "报告与运行目录不一致"}
                elif name.endswith(".csv"):
                    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
                    reader.fieldnames = [k.strip() for k in reader.fieldnames or []]
                    history = []
                    for row in reader:
                        if len(history) >= 5000 or "epoch" not in row:
                            raise ValueError
                        history.append(numbers({k: float(v) for k, v in row.items() if v}))
                    metrics["逐轮"] = history
                    if history:
                        params["日志记录轮数"] = len(history)
                        params["日志末轮 epoch"] = history[-1]["epoch"]
                        metrics["epochs.末轮"] = history[-1]
            else:
                read(root, name)
            info["state"] = "可读"
        except FileNotFoundError:
            info["state"] = "不存在"
        except PermissionError:
            info["state"] = "无权读取"
        except OSError:
            info["state"] = "未核验"
        except (TypeError, AttributeError, ValueError, KeyError, csv.Error, OverflowError, RecursionError):
            return {"error": f"{key} 报告格式异常或超限，请核对"}
    return dict(files=files, metrics=metrics, parameters=params, directory=directory,
                splits=split_paths(root, record, directory), scenes=scenes,
                figures=plots(root, directory, cache) if cache and directory else {})


def output_dir(root, path):
    path = path.removeprefix(str(root) + "/").removeprefix("/workspace/").rstrip("/")
    match = re.fullmatch(r"(?:runs/detect|run/detect|run)/([^/]+)(?:/weights/(?:best|last)\.pt|/results\.csv)?", path)
    if not match:
        return None
    target = root / BASE / match[1]
    original = root / path.split("/weights/")[0].removesuffix("/results.csv")
    if original == target or MIGRATED.get(str(original)) == str(target):
        return str(target.relative_to(root))
    return None


def supplements(root, directories, warnings):
    matched = {}
    try:
        raw = read(root, INDEX, True)
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        rows = []
        for row in reader:
            if len(rows) >= 1000:
                raise ValueError
            rows.append((reader.line_num, row))
    except FileNotFoundError:
        return matched, None
    except (OSError, ValueError, csv.Error):
        warnings.append("补充索引不可用")
        return matched, None
    for line, row in rows:
        try:
            data = {k: row[k].strip() for k in COLUMNS if k in row and row[k]}
            if None in row or None in row.values() or not all(map(safe, data.values())):
                raise ValueError
            paths = []
            if data.get("summary", "").endswith(".json"):
                summary = json.loads(read(root, data["summary"], True))
                if summary.get("run_dir"):
                    paths.append(summary["run_dir"])
            else:
                data.pop("summary", None)
            if data.get("results", "").endswith("/results.csv"):
                paths.append(data.pop("results"))
            if data.get("weights"):
                paths.append(data.pop("weights"))
            if data.get("status") == "locked_baseline_eval_completed":
                paths.append(data["model"])
            targets = {output_dir(root, path) for path in paths}
            if len(targets) != 1 or not targets <= directories:
                raise ValueError
            directory = targets.pop()
            if directory in matched:
                matched[directory] = {"error": "多条索引指向同一目录，请复核"}
                continue
            if "data" in data:
                data["dataset"] = data.pop("data")
            data.update(index_id=data.pop("run_id"), index_line=line)
            matched[directory] = data
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            warnings.append(f"索引第 {line} 行未能唯一匹配，请复核")
    return matched, len(rows)


def collect(root, cache=None):
    base = root / BASE
    if root.resolve(strict=True) != root or (root / "run").is_symlink() or base.is_symlink():
        raise ValueError
    directories = sorted(f"{BASE}/{p.name}" for p in base.iterdir()
                         if not p.is_symlink() and p.is_dir() and not p.name.startswith("."))
    rows, warnings = [], []
    if (root / "runs/detect").exists():
        warnings.append("已忽略旧目录 runs/detect/")
    matched, index_count = supplements(root, set(directories), warnings)
    originals = {dst: src for src, dst in MIGRATED.items()}
    for line, directory in enumerate(directories, 1):
        item = dict(line=line)
        rows.append(item)
        if not safe(directory):
            item["error"] = "目录名含敏感或非法内容"
            continue
        item["directory"] = directory
        original = originals.get(str(root / directory))
        if original:
            item["original"] = str(Path(original).relative_to(root))
        data = dict(status="", dataset="")
        indexed = matched.get(directory, {})
        data.update(indexed)
        if "error" in data:
            item["error"] = data["error"]
            continue
        data.update(run_id=directory, config=directory + "/args.yaml")
        try:
            args = yaml.safe_load(read(root, data["config"], True))
            if not isinstance(args, dict):
                raise ValueError
            for key in ("model", "data", "epochs", "lr0", "freeze", "device", "task", "batch", "imgsz", "optimizer", "seed"):
                if args.get(key) is not None and safe(str(args[key])):
                    data["dataset" if key == "data" else key] = str(args[key])
        except OSError:
            pass
        except (ValueError, yaml.YAMLError, RecursionError):
            item["error"] = "args.yaml 格式异常或超限"
            continue
        details = evidence(root, data, directory, cache)
        if "error" in details:
            item.update(details)
            continue
        stopped = re.fullmatch(r"stopped_after_(\d{1,6})_epochs", data["status"])
        if stopped:
            details["parameters"].setdefault("epochs_completed", int(stopped[1]))
        for key, value in indexed.items():
            if value != data.get(key):
                details["parameters"]["索引原值 · " + key] = value
                if key in ("model", "dataset", "epochs", "device", "freeze", "lr0") and data["status"] != "locked_baseline_eval_completed":
                    old, new = (root / local_path(root, v) for v in (value, data[key]))
                    if old != new and not (key == "dataset" and old / "data.yaml" == new):
                        item["conflict"] = f"索引与 args.yaml 的 {key} 不一致"
        item.update(data=data, **details)
    batches = {r["directory"]: plots(root, r["directory"], cache, BATCHES)
               for r in rows if cache and "data" in r}
    return dict(rows=rows, warnings=warnings, index_count=index_count, batches=batches,
                sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    migration = Path("runtime/detect-migration.json")
    if migration.exists():
        MIGRATED = json.loads(migration.read_text())
    old = Path("runtime/imports.json")
    previous = json.loads(old.read_text()) if old.exists() else {}
    sources = {}
    for path in json.loads(Path("runtime/projects.json").read_text())["projects"]:
        root = Path(path)
        try:
            sources[path] = collect(root, Path("runtime/figures"))
        except FileNotFoundError:
            sources[path] = {"error": "缺少 run/detect/，旧目录和索引不能单独导入。"}
        except PermissionError:
            sources[path] = {"error": "无权读取 run/detect/"}
        except (OSError, ValueError, RuntimeError):
            sources[path] = {"error": "目录不可用或包含软链接，请复核"}
        if "error" in sources[path] and previous.get("source") == BASE:
            prior = previous["projects"].get(path, {})
            if "rows" in prior:
                sources[path]["previous"] = prior
            elif "previous" in prior:
                sources[path]["previous"] = prior["previous"]
    print(json.dumps({"source": BASE, "time": datetime.now(timezone.utc).isoformat(), "projects": sources}, allow_nan=False))
