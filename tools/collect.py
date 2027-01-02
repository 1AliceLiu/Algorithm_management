"""Discover experiments only under runs/. Indexes are optional evidence."""
import csv
import hashlib
import io
import json
import math
import os
import re
import stat
import runpy
import sys
import tempfile
import yaml
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

scan = runpy.run_path(str(Path(__file__).with_name("scan.py")))
BASE = scan["BASE"]
COLUMNS = "run_id group task date model data dataset epochs lr0 freeze device status metrics_summary config summary results log weights".split()
INDEX = "experiments/index.csv"
LIMIT = 4 * 1024 * 1024
PLOTS = ("labels.jpg", "results.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxPR_curve.png",
         "BoxR_curve.png", "confusion_matrix.png", "confusion_matrix_normalized.png")


@contextmanager
def regular_file(root, name):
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
        yield fd
    finally:
        os.close(fd)


def read(root, name, content=False):
    with regular_file(root, name) as fd:
        if content:
            with os.fdopen(fd, "rb", closefd=False) as f:
                raw = f.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise ValueError("文件超限")
            return raw


def checkpoint(root, key):
    # Only catalogued runs with a result image can be selected. No request path is opened.
    try:
        path = next((name for directory in scan["experiments"](root) for role in ("best", "last")
                     if hashlib.sha256((name := f"{directory}/weights/{role}.pt").encode()).hexdigest() == key), None)
        if not path:
            return {"status": "实验不可用"}
        with regular_file(root, path) as fd:
            before = os.fstat(fd)
            if not before.st_size:
                return {"status": "文件为空"}
            digest = hashlib.sha256()
            while block := os.read(fd, 1024 * 1024):
                digest.update(block)
            with regular_file(root, path) as current:
                after = os.fstat(current)
            if any(getattr(before, field) != getattr(after, field)
                   for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")):
                return {"status": "读取期间文件变化"}
            return dict(status="已核验", sha256=digest.hexdigest(), size=before.st_size,
                        modified=datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat())
    except PermissionError:
        return {"status": "无权读取"}
    except FileNotFoundError:
        return {"status": "文件缺失"}
    except (ValueError, OSError):
        return {"status": "文件不可用"}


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


def initial_weight(root, args):
    resume = args.get("resume")
    pretrained = args.get("pretrained")
    value = resume if isinstance(resume, str) and resume else (
        pretrained if isinstance(pretrained, str) and pretrained else args.get("model"))
    if not safe(value) or not value.endswith(".pt") or (pretrained is False and not resume):
        return ""
    path = Path(local_path(root, value))
    if ".." in path.parts or "\\" in value:
        return ""
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def class_order(names, count=None):
    if isinstance(names, dict):
        names = [names.get(i, names.get(str(i))) for i in range(len(names))]
    if (not isinstance(names, list) or not names or (count is not None and count != len(names))
            or not all(safe(v) and v.strip() for v in names) or len(set(names)) != len(names)):
        return ""
    text = ", ".join(f"{i}: {name}" for i, name in enumerate(names))
    return text if len(text) <= 1000 else ""


def split_paths(root, record, directory, context=None):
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
        if context is not None and isinstance(doc, dict):
            classes = class_order(doc.get("names"), doc.get("nc"))
            if classes:
                context["classes"] = classes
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
            target = cache / digest
            if not target.is_file() or target.stat().st_size != len(raw):
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                    tmp.write(raw)
                os.replace(tmp.name, target)
            figures[name] = {"state": "可读", "digest": digest}
    return figures


def evidence(root, record, directory, cache, context):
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
                    for field in ("model", "weights"):
                        weight = doc.get(field)
                        digest = doc.get(field + "_sha256")
                        if (isinstance(weight, str) and output_dir(root, weight) == directory
                                and weight.endswith(("/weights/best.pt", "/weights/last.pt"))
                                and isinstance(digest, str) and re.fullmatch("[a-fA-F0-9]{64}", digest)):
                            context.setdefault(Path(weight).stem + "_reports", {})[key + "." + field] = digest.lower()
                    if key == "summary":
                        for field in ("status", "stop_reason", "git_commit", "started_at", "finished_at",
                                      "environment", "gpu", "model_architecture", "dataset_version", "parent_version"):
                            value = train.get(field, doc.get(field))
                            if safe(value) and value:
                                context[field] = value
                        if train.get("early_stopped") is True:
                            context["early_stopped"] = True
                        if doc.get("model") == directory + "/weights/best.pt" and re.fullmatch(
                                "[a-fA-F0-9]{64}", str(doc.get("model_sha256", ""))):
                            context["best_hash"] = doc["model_sha256"]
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
                        if (doc["weights"].endswith(("/weights/best.pt", "/weights/last.pt"))
                                and doc.get("split") == "test" and safe(doc.get("data")) and doc["data"]):
                            actual = split_paths(root, {"dataset": doc["data"]}, None).get("配置测试集")
                            if actual:
                                context["test_path"] = actual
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
                                if weight.endswith(f"/weights/{label}.pt"):
                                    context.setdefault(label + "_reports", {})[key + ".weights." + label] = digest.lower()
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
                splits=split_paths(root, record, directory, context), scenes=scenes,
                figures=plots(root, directory, cache) if cache and directory else {})


def output_dir(root, path):
    path = path.removeprefix(str(root) + "/").removeprefix("/workspace/").rstrip("/")
    directory = re.sub(r"/(?:weights/(?:best|last)\.pt|results\.csv)$", "", path)
    if directory.startswith("runs/") and not any(p.startswith(".") for p in directory.split("/")):
        return directory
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


def class_mapping(doc, spec, protocol, snapshot):
    # This frozen legacy protocol declares class 0=head and class 1=helmet in protocol.md.
    if (protocol, snapshot) == (
        "46c2f271d7c4e5c115d2e46abe091c56e1ab934cbaa830585bfa5f2739201fa9",
        "f4f00d4ef57066f1ea9ad60c0d0eabd965a6d670d0e04668fc42f7e87c78fb78",
    ):
        labels = ["head", "helmet"]
    elif doc.get("protocol_sha256") == protocol and doc.get("manifest_sha256") == snapshot:
        labels = spec.get("class_names")
    else:
        return None
    if (not isinstance(labels, list) or not labels or not all(safe(v) and v for v in labels)
            or len(set(labels)) != len(labels) or doc.get("class_names", labels) != labels):
        return None
    return labels


def final_reports(root, contexts):
    """Read only frozen evaluation metadata. No weights, samples or executable project code."""
    exp = root / "experiments"
    if exp.is_symlink() or not exp.is_dir():
        return
    try:
        folders = sorted(exp.glob("final_eval_*"), reverse=True)
    except OSError:
        return
    for folder in folders:
        if folder.is_symlink() or not re.fullmatch(r"final_eval_\d{8}", folder.name):
            continue
        manifest = folder / "test_lists/manifest.json"
        try:
            raw = read(root, manifest, True)
            spec = json.loads(raw)
            protocol = read(root, folder / "protocol.md", True)
            hashes = spec["list_sha256"]
            if not protocol or not hashes or not all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()):
                continue
            snapshot = hashlib.sha256(raw).hexdigest()
            protocol_hash = hashlib.sha256(protocol).hexdigest()
            reports = sorted(folder.glob("eval_*.json"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            continue
        for report in reports:
            if not re.fullmatch(r"eval_[\w-]+\.json", report.name) or not safe(report.name):
                continue
            try:
                content = read(root, report, True)
                doc = json.loads(content)
                directory = output_dir(root, doc["model"])
                if directory not in contexts or not doc["model"].endswith("/weights/best.pt"):
                    continue
                ctx = contexts[directory]
                if (not ctx.get("best_hash") or doc.get("model_sha256") != ctx["best_hash"]
                        or root / doc["test_lists_manifest"] != manifest):
                    continue
                params = doc["eval_params"]
                thresholds = (params.get("conf"), params.get("iou"), doc.get("match_iou"),
                              doc.get("detection_conf_for_subset_metrics"))
                if not all(type(v) in (int, float) and 0 <= v <= 1 for v in thresholds):
                    continue
                if not all(type(params.get(k)) is int and params[k] > 0 for k in ("imgsz", "max_det")):
                    continue
                if any(doc.get(k) is None or doc[k] != spec.get(k) for k in (
                        "eval_params", "detection_conf_for_subset_metrics", "match_iou")):
                    continue
                scores = doc["metrics"]
                classes = class_mapping(doc, spec, protocol_hash, snapshot)
                if not classes or any(list(v) != classes for k, v in scores.items() if k.endswith("_per_class")):
                    continue
                values = numbers(scores)
                for k, sub in (("helmet_recall", "recall"), ("bare_head_recall", "recall"),
                               ("soft_hat_as_helmet_rate", "soft_hat_as_helmet_rate"), ("dark_miss_rate", "value"),
                               ("field_false_alarm_rate", "field_false_alarm_rate"), ("field_missed_alarm_rate", "value")):
                    if isinstance(scores.get(k), dict):
                        values[k] = numbers(scores[k]).get(sub)
                ctx.setdefault("reports", []).append(dict(
                    path=str(report.relative_to(root)), sha256=hashlib.sha256(content).hexdigest(),
                    manifest=str(manifest.relative_to(root)), snapshot=snapshot,
                    protocol=protocol_hash, classes=classes, scores=values))
            except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError):
                continue


def collect(root, cache=None):
    directories = scan["experiments"](root)
    rows, warnings, contexts = [], [], {}
    matched, index_count = supplements(root, set(directories), warnings)
    for line, directory in enumerate(sorted(directories), 1):
        item = dict(line=line)
        rows.append(item)
        if not safe(directory):
            item["error"] = "目录名含敏感或非法内容"
            continue
        item["directory"] = directory
        data = dict(status="", dataset="")
        indexed = matched.get(directory, {})
        data.update(indexed)
        if "error" in data:
            item["error"] = data["error"]
            continue
        data.update(run_id=directory, config=directory + "/args.yaml")
        context = {}
        args = {}
        try:
            args = yaml.safe_load(read(root, data["config"], True))
            if not isinstance(args, dict):
                raise ValueError
            weight = initial_weight(root, args)
            if weight:
                context["initial_weight"] = weight
            if args.get("resume"):
                context["resumed"] = True
            if args.get("split", "val") != "val":
                context["non_val_split"] = True
            for key in ("model", "data", "epochs", "lr0", "freeze", "device", "task", "batch", "imgsz", "optimizer", "seed"):
                if args.get(key) is not None and safe(str(args[key])):
                    data["dataset" if key == "data" else key] = str(args[key])
        except OSError:
            pass
        except (ValueError, yaml.YAMLError, RecursionError):
            item["error"] = "args.yaml 格式异常或超限"
            continue
        details = evidence(root, data, directory, cache, context)
        if "error" in details:
            item.update(details)
            continue
        if safe(args.get("name")) and args["name"].strip() and len(args["name"]) <= 160:
            context["run_name"] = args["name"]
        try:
            meta = json.loads(read(root, directory + "/experiment.json", True))
            if isinstance(meta, dict) and meta.get("run_name", Path(directory).name) == Path(directory).name:
                classes = class_order(meta.get("class_order"))
                if classes:
                    context["classes"] = classes
        except (OSError, ValueError, RecursionError):
            pass
        if args.get("single_cls"):
            context.pop("classes", None)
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
        best = details["parameters"].get("best SHA-256（报告值）")
        if best:
            context["best_hash"] = best
        contexts[directory] = context
    # Keep derived display fields out of the revision payload.
    final_reports(root, contexts)
    batches = {r["directory"]: plots(root, r["directory"], cache, BATCHES)
               for r in rows if cache and "data" in r}
    return dict(rows=rows, warnings=warnings, index_count=index_count, batches=batches, contexts=contexts,
                sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def refresh_one(key, checkpoint_key=None):
    # Only a catalog key crosses the socket. Never accept a filesystem path from the client.
    projects = json.loads(Path("runtime/projects.json").read_text())["projects"]
    path = next((p for p in projects if hashlib.sha256(p.encode()).hexdigest() == key), None)
    if not path:
        raise ValueError("Unknown project")
    root = Path(path)
    if root.resolve(strict=True) != root:
        raise ValueError("Invalid project root")
    if checkpoint_key is not None:
        if not re.fullmatch("[a-f0-9]{64}", checkpoint_key):
            raise ValueError("Invalid checkpoint")
        return json.dumps(checkpoint(root, checkpoint_key))
    update = Path("runtime/updates") / (key + ".json")
    source = collect(root, Path("runtime/figures"))
    snapshot = dict(source=BASE, time=datetime.now(timezone.utc).isoformat(), projects={path: source})
    raw = json.dumps(snapshot, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=update.parent, delete=False) as tmp:
        tmp.write(raw)
    os.replace(tmp.name, update)
    return hashlib.sha256(raw).hexdigest()


if __name__ == "__main__" and sys.argv[1:] == ["--one"]:
    try:
        key, sep, ref = sys.stdin.readline(132).strip().partition(" ")
        print(refresh_one(key, ref if sep else None))
    except (OSError, ValueError, RuntimeError):
        print("failed")
elif __name__ == "__main__":
    old = Path("runtime/imports.json")
    previous = json.loads(old.read_text()) if old.exists() else {}
    sources = {}
    for path in json.loads(Path("runtime/projects.json").read_text())["projects"]:
        root = Path(path)
        try:
            sources[path] = collect(root, Path("runtime/figures"))
        except FileNotFoundError:
            sources[path] = {"error": "缺少 runs/，旧目录和索引不能单独导入。"}
        except PermissionError:
            sources[path] = {"error": "无权读取 runs/"}
        except (OSError, ValueError, RuntimeError):
            sources[path] = {"error": "目录不可用或包含软链接，请复核"}
        if "error" in sources[path] and previous.get("source") == BASE:
            prior = previous["projects"].get(path, {})
            if "rows" in prior:
                sources[path]["previous"] = prior
            elif "previous" in prior:
                sources[path]["previous"] = prior["previous"]
    print(json.dumps({"source": BASE, "time": datetime.now(timezone.utc).isoformat(), "projects": sources}, allow_nan=False))
