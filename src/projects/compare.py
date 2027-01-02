"""Read-only P0.4 views. Never infer a winner from a training curve."""
import hashlib
import json
import math
import re
from collections import Counter

from . import history

TASK_METRICS = {
    "classify": ("metrics/accuracy_top1", "metrics/accuracy_top5"),
    "detect": ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"),
}


def ratio(value):
    return type(value) in (int, float) and 0 <= value <= 1


def describe(item, context):
    data, params = item["data"], item.get("parameters", {})
    status = data.get("status") or context.get("status", "")
    training, evaluation = history.STATES.get(status, ("待核实", "待核实"))
    origin = "索引" if data.get("status") else "训练摘要"
    reason = f"{origin} · {status}" if status else "缺少明确的终止记录"
    if status.startswith("stopped_after_"):
        training = "已停止"
    stop = context.get("stop_reason", "")
    signals = {"early_stopping": "提前停止", "early_stopped": "提前停止",
               "cancelled": "手动中止", "manual_stop": "手动中止", "failed": "训练异常", "error": "训练异常"}
    evidence = (status, context.get("status"), stop)
    states = {signals[s] for s in evidence if s in signals}
    if context.get("early_stopped"):
        states.add("提前停止")
    complete = any(history.STATES.get(s, ("",))[0] == "已完成" for s in evidence)
    if len(states) > 1 or (complete and (states.intersection({"训练异常", "手动中止"})
                                         or any((s or "").startswith("stopped_after_") for s in evidence))):
        training, reason = "待核实", "终止证据冲突"
    elif states:
        training = states.pop()
        reason = ("训练摘要 · early_stopped" if context.get("early_stopped")
                  else next(s for s in evidence if s in signals))
    summary_eval = history.STATES.get(context.get("status"), ("", "待核实"))[1]
    if summary_eval != "待核实" and summary_eval != evaluation:
        evaluation = "待核实"
    scores = item["metrics"].get("test.overall", {})
    if (any(ratio(r.get("scores", {}).get(k)) for r in context.get("reports", []) for k in LABELS)
            or (context.get("test_path") and any(ratio(scores.get(k)) for k in TASK_METRICS.get(data.get("task"), ())))):
        evaluation = "独立测试完成"
    epochs = item["metrics"].get("逐轮", [])
    ids = [r.get("epoch") for r in epochs]
    notes = []
    if not ids:
        notes.append("无逐轮记录")
    elif any(not isinstance(i, (int, float)) or i < 0 or not float(i).is_integer() for i in ids):
        notes.append("轮次编号异常")
    else:
        if ids[0] == 0:
            notes.append("从 0 编号")
        if ids[0] > 1:
            notes.append("可能为续训或缺少起始记录")
        if len(set(ids)) != len(ids):
            notes.append("重复轮次")
        if any(b < a for a, b in zip(ids, ids[1:])):
            notes.append("轮次回退，需核对续训")
        if any(b > a + 1 for a, b in zip(ids, ids[1:])):
            notes.append("轮次断档")
    completed = params.get("epochs_completed")
    if completed is None:
        notes.append("完成轮数缺少明确证据")
    fields = {
        "任务": data.get("task"), "实验组": data.get("group"), "模型架构": context.get("model_architecture"),
        "初始模型 / 权重": context.get("initial_weight") or data.get("model"), "父版本": context.get("parent_version"),
        "计划轮数": data.get("epochs") if data.get("epochs") not in (None, "") else params.get("configured_epochs"),
        "日志记录数": len(ids), "末行 epoch": ids[-1] if ids else None, "已证实完成轮数": completed,
        "最佳轮次（报告）": params.get("best_epoch"),
        **{k: data.get(k) for k in ("batch", "imgsz", "optimizer", "lr0", "freeze", "seed", "device")},
        "训练数据引用": data.get("dataset"), "数据版本": context.get("dataset_version"),
        **{k: item.get("splits", {}).get(k) for k in ("配置", "训练集", "验证集", "配置测试集")},
        **{k: context.get(k) for k in ("gpu", "git_commit", "environment", "started_at", "finished_at")},
    }
    return dict(training=training, evaluation=evaluation, reason=reason, notes=notes, fields=fields,
                task=data.get("task") or "待核实", group=data.get("group") or "未分组",
                baseline=status == "locked_baseline_eval_completed", context=context)


def pending(training, evaluation):
    return training == "已完成" and evaluation in ("待独立测试", "部分评估完成")


def run_summary(current, source, plan):
    """Only visible, saved runs. Never attach a new report to a different revision."""
    visible = history.visible_dirs(source)
    matched = {r["uid"] for r in plan if r["action"] == "跳过"}
    rows = []
    for uid, record in current.items():
        item = record["payload"]
        directory = item.get("directory")
        if directory not in visible:
            continue
        context = source.get("contexts", {}).get(directory, {}) if uid in matched else {}
        info = describe(item, context)
        rows.append(dict(uid=uid, revision=record["revision"], directory=directory,
                         dataset=item["data"].get("dataset"), training=info["training"],
                         evaluation=info["evaluation"], baseline=info["baseline"],
                         logged=bool(item["metrics"].get("逐轮")),
                         digest=item["files"].get("epochs", {}).get("sha256"),
                         reports=[r["path"] for r in context.get("reports", [])]))
    # Identical logs may be copies. Do not silently merge separate run identities.
    logs = Counter(r["digest"] for r in rows if r["digest"] and r["logged"] and not r["baseline"])
    counts = Counter()
    for row in rows:
        state = row["training"]
        if row["baseline"]:
            row["excluded"] = "评估基线"
        elif logs[row["digest"]] > 1:
            row["excluded"] = "相同日志待核实"
        elif state == "待核实" and not row["logged"]:
            row["excluded"] = "训练证据不足"
        if "excluded" in row:
            counts["excluded"] += 1
            continue
        counts["total"] += 1
        counts[state] += 1
        if state in ("提前停止", "手动中止", "已停止"):
            counts["stopped"] += 1
        if pending(state, row["evaluation"]):
            counts["pending"] += 1
    return dict(rows=rows, counts=counts)


def choices(project, source, plan):
    """Bind every selector to the project, experiment, version and report contents."""
    options = []
    for item, entry in zip(source.get("rows", []), plan):
        if entry["action"] in ("异常", "冲突"):
            continue
        version = entry["version"] if entry["action"] == "跳过" else 0
        if project["status"] == "已归档" and not version:
            continue
        directory = item["directory"]
        context = source.get("contexts", {}).get(directory, {})
        uid = entry["uid"] if version else item["data"]["run_id"]
        token = hashlib.sha256(json.dumps([project["id"], uid, version, item, context],
                                          sort_keys=True).encode()).hexdigest()
        options.append(dict(item=dict(item, data=dict(item["data"], run_id=uid)), token=token,
                            line=0 if version else item["line"], revision=version,
                            name=directory.removeprefix("runs/"), **describe(item, context)))
    return options


LABELS = {
    "new_scene_mAP50": "新场景 mAP50", "new_scene_mAP50_95": "新场景 mAP50-95",
    "old_scene_mAP50": "旧场景 mAP50", "old_scene_mAP50_95": "旧场景 mAP50-95",
    "helmet_recall": "安全帽召回率", "bare_head_recall": "裸头召回率",
    "soft_hat_as_helmet_rate": "软帽误判为安全帽", "dark_miss_rate": "暗光漏检率",
    "field_false_alarm_rate": "现场误报帧占比", "field_missed_alarm_rate": "现场漏报率",
}


def strict_comparison(left, right):
    reasons = []
    if left["task"] != right["task"] or left["task"] == "待核实":
        reasons.append("任务类型不同或未确认")
    elif left["task"] != "detect":
        reasons.append("当前固定清单指标仅适用于检测任务")
    pairs = [(x, y) for x in left["context"].get("reports", []) for y in right["context"].get("reports", [])
             if x["snapshot"] == y["snapshot"] and x["protocol"] == y["protocol"] and x["classes"] == y["classes"]]
    if not pairs:
        reasons.append("未找到测试清单、评测协议、阈值及类别均可核对的共同报告")
    elif len(pairs) > 1:
        reasons.append("匹配到多组评测报告，需先确定唯一评测口径")
    metrics = []
    if not reasons:
        x, y = pairs[0]
        for key, label in LABELS.items():
            first, second = x["scores"].get(key), y["scores"].get(key)
            if key not in x["scores"] and key not in y["scores"]:
                continue
            delta = trend = None
            if ratio(first) and ratio(second):
                delta = round((second - first) * 100, 4)
                better = delta < 0 if key.endswith("_rate") else delta > 0
                trend = "持平" if not delta else "改善" if better else "退化"
            metrics.append((label, key, first, second, delta, trend))
        if not any(m[4] is not None for m in metrics):
            reasons.append("缺少双方均有数值的受支持指标")
    return dict(reasons=reasons, metrics=metrics, reports=pairs[0] if not reasons else ())


def path_status(a, b):
    if not a or not b:
        return "待核实"
    return "相同" if a == b else "不同"


def compare(left, right):
    result = strict_comparison(left, right)
    a, b = (run["item"].get("splits", {}) for run in (left, right))
    val = path_status(a.get("验证集"), b.get("验证集"))
    test = path_status(a.get("配置测试集"), b.get("配置测试集"))
    actual = path_status(left["context"].get("test_path"), right["context"].get("test_path"))
    groups, notes = [], []
    if not result["reasons"]:
        level = "严格对比"
    elif left["task"] != right["task"] or left["task"] not in ("detect", "classify"):
        level = "仅参数与曲线"
        notes.append("任务不同、未确认或暂不支持。")
    else:
        keys = TASK_METRICS[left["task"]]
        x, y = left["item"]["metrics"], right["item"]["metrics"]

        def add(title, path, *sources):
            for source in sources:
                rows = []
                for key in keys:
                    first, second = x.get(source, {}).get(key), y.get(source, {}).get(key)
                    if ratio(first) and ratio(second):
                        rows.append((key, first, second, (second - first) * 100))
                if rows:
                    groups.append(dict(title=title, path=path, source=source, rows=rows))
                    return

        if val == "相同" and not any(r["context"].get("non_val_split") for r in (left, right)):
            add("末轮验证", a["验证集"], "epochs.末轮")
            add("最佳验证", a["验证集"], "summary.best_val", "summary.best_epoch_metrics",
                "results.best_val", "results.best_epoch_metrics")
            if not groups:
                notes.append("缺少同来源、同名的有效验证指标。")
        elif val == "相同":
            notes.append("训练配置的 split 非 val，未计算验证差值。")
        else:
            notes.append(f"验证集路径{val}，未计算验证差值。")
        if actual == "相同":
            add("独立测试", left["context"]["test_path"], "test.overall")
            if not groups or groups[-1]["source"] != "test.overall":
                notes.append("测试报告缺少共同有效指标。")
        else:
            notes.append(f"报告中的实际测试路径{actual}，未计算测试差值。")
        level = "参考对比" if groups else "仅参数与曲线"
    return dict(result, level=level, groups=groups, notes=notes, val=val, test=test)


def evaluation_rows(analyses):
    """Align candidates by column without mixing distinct baseline reports or metric sources."""
    sections = {}
    width = len(analyses) + 1
    for i, result in enumerate(analyses, 1):
        if result["reports"]:
            base, candidate = result["reports"]
            section = sections.setdefault(("固定清单独立评估", "", base["sha256"]),
                                          dict(metrics={}, reports={0: base}))
            section["reports"][i] = candidate
            for _, key, x, y, delta, trend in result["metrics"]:
                row = section["metrics"].setdefault(key, [None] * width)
                row[0], row[i] = (x, None, None), (y, delta, trend)
        for group in result["groups"]:
            identity = group["title"], group["source"], group["path"]
            section = sections.setdefault(identity, dict(metrics={}, reports={}))
            for key, x, y, delta in group["rows"]:
                row = section["metrics"].setdefault(key, [None] * width)
                row[0], row[i] = (x, None, None), (y, delta, None)
    return sections


def best_values(last, keys):
    best = {}
    for key in keys:
        if re.fullmatch(r"(?:train|val)/(?:\w+_)?loss", key):
            pick = min
        elif re.fullmatch(r"metrics/(?:mAP50(?:-95)?|accuracy_top[15]|(?:\w+_)?(?:accuracy|precision|recall|f1))(?:\([BMP]\))?", key):
            pick = max
        else:
            continue
        values = [row.get(key) for row in last]
        valid = [v for v in values if type(v) in (int, float) and math.isfinite(v)]
        if len(valid) >= 2:
            best[key] = pick(valid)
    return best
