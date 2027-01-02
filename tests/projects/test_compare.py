"""Run from the web image with python -B -."""
from src.projects.compare import compare, describe, evaluation_rows, best_values, run_summary, pending

row = dict(data=dict(task="detect", epochs="100"), metrics={"逐轮": [{"epoch": n} for n in (0, 1, 1, 3)]})
detail = describe(row, {})
assert detail["training"] == "待核实" and detail["fields"]["已证实完成轮数"] is None
assert {"重复轮次", "轮次断档", "从 0 编号"} <= set(detail["notes"])
assert describe(row, {"early_stopped": True})["training"] == "提前停止"
assert describe(row, {"status": "cancelled"})["training"] == "手动中止"
assert describe(row, {"status": "failed"})["training"] == "训练异常"
assert describe(row, {"status": "failed", "early_stopped": True})["training"] == "待核实"
assert describe(dict(row, data={"epochs": 0}), {})["fields"]["计划轮数"] == 0
assert describe(row, {"initial_weight":"a.pt"})["fields"]["初始模型 / 权重"] == "a.pt"
assert pending("已完成", "部分评估完成") and not pending("已完成", "待核实")
assert not pending("提前停止", "待独立测试")
assert describe(dict(row, metrics={"test.overall":{"metrics/recall(B)":0}}),
                {"test_path":"test"})["evaluation"] == "独立测试完成"
for scores in ({"count":0}, {"metrics/recall(B)":2}, {"metrics/recall(B)":True}):
    assert describe(dict(row, metrics={"test.overall":scores}), {"test_path":"test"})["evaluation"] == "待核实"
def saved(name, status, digest):
    return dict(revision=2, payload=dict(row, directory=name, data=dict(status=status),
                                        files={"epochs":{"sha256":digest}}))

waiting = "completed_training_not_yet_evaluated_on_independent_test"
assert describe(dict(row, data={"status":waiting}),
                {"status":"evaluated_on_fixed_independent_test"})["evaluation"] == "待核实"
current = {name:saved(name, status, digest) for name,status,digest in [
    ("done",waiting,"1"), ("early","early_stopping","2"), ("cancel","cancelled","3"),
    ("stop","stopped_after_10_epochs","4"), ("failed","failed","5"), ("unknown","","6"),
    ("base","locked_baseline_eval_completed","7"), ("copy","completed","8"), ("other","completed","8"),
    ("hidden","completed","9")]}
source = dict(rows=[dict(directory=k) for k in current if k!="hidden"],
              contexts={"done":{"reports":[{"path":"new.json","scores":{"new_scene_mAP50":0.7}}]}})
summary = run_summary(current, source, [{"uid":"done","action":"更新"}])
assert len(summary["rows"]) == 9 and summary["rows"][0]["reports"] == []
assert summary["counts"] == {"total":6, "已完成":1, "pending":1, "stopped":3, "提前停止":1, "手动中止":1,
                             "已停止":1, "训练异常":1, "待核实":1, "excluded":3}
assert run_summary(current, source, [{"uid":"done","action":"跳过"}])["counts"]["pending"] == 0
print("PASS: latest visible runs, duplicates, baseline, stop categories, pending and revision isolation")
for one,two in [("failed","completed"),("completed","failed")]:
    assert describe(dict(row, data={"status":one}), {"status":two})["training"] == "待核实"
report = dict(snapshot="same", protocol="same", classes=["head"], scores=dict(
    new_scene_mAP50=0.5, dark_miss_rate=0.1, field_missed_alarm_rate=None))
def option(r):
    return dict(item=row, task="detect", context={"reports": [r]})

a = option(report)
b = option(dict(report, scores=dict(new_scene_mAP50=0.7, dark_miss_rate=0.2, field_missed_alarm_rate=None)))
result = compare(a, b)
assert not result["reasons"]
assert [m[-2:] for m in result["metrics"]] == [(20, "改善"), (10, "退化"), (None, None)]
for key in ("snapshot", "protocol", "classes"):
    assert compare(a, option(dict(report, **{key: "different"})))["reasons"]
assert compare(a, dict(b, task="classify"))["reasons"]
assert compare(dict(a, task="classify"), dict(b, task="classify"))["reasons"]
print("PASS: status, epoch gaps, common protocol, percent points, regression, null and mismatches")


def sample(value, val="/val", test="/test", actual=None, task="detect"):
    scores = {"metrics/mAP50(B)": value, "metrics/accuracy_top1": value, "train/loss": 12}
    return dict(task=task, context={"test_path": actual}, item=dict(
        splits={"验证集": val, "配置测试集": test},
        metrics={k: scores for k in ("epochs.末轮", "summary.best_val", "test.overall")}))


base, candidate = sample(0), sample(0.25, test="/other")
r = compare(base, candidate)
assert r["level"] == "参考对比" and r["test"] == "不同"
assert [g["title"] for g in r["groups"]] == ["末轮验证", "最佳验证"]
assert all(g["rows"] == [("metrics/mAP50(B)", 0, 0.25, 25)] for g in r["groups"])
assert compare(candidate, base)["groups"][0]["rows"][0][-1] == -25
for other in [sample(1, "/val/sub"), sample(None), sample(True), sample(2), sample(.3, task="classify"),
              dict(candidate, context={"non_val_split": True})]:
    assert compare(base, other)["level"] == "仅参数与曲线"
assert not compare(sample(1, None), sample(0, None))["groups"]
assert not compare(sample(1, None, actual="/a"), sample(0, None, actual="/b"))["groups"]
r = compare(sample(1, None, actual="/a"), sample(0, None, actual="/a"))
assert [g["source"] for g in r["groups"]] == ["test.overall"]
r = compare(sample(0, task="classify"), sample(1, task="classify"))
assert r["groups"][0]["rows"] == [("metrics/accuracy_top1", 0, 1, 100)]
assert compare(a, b)["level"] == "严格对比" and not compare(a, b)["groups"]
print("PASS: reference paths, separate splits, zero, invalid values, task filtering and strict priority")

rows = evaluation_rows([compare(base, sample(.2)), compare(base, sample(.6, "/other")),
                        compare(base, sample(.3))])
assert len(rows) == 2
assert next(iter(rows.values()))["metrics"]["metrics/mAP50(B)"] == [
    (0, None, None), (.2, 20, None), None, (.3, 30, None)]
first = dict(report, path="a", sha256="one", manifest="list")
other = dict(first, path="b")
strict = compare(option(first), option(other))
second = compare(option(dict(first, sha256="two")), option(other))
assert len(evaluation_rows([strict, strict, second])) == 2
keys = ["metrics/mAP50(B)", "val/loss", "train/cls_loss", "metrics/macro_f1",
        "val/extra", "metrics/unknown", "metrics/recall(B)"]
last = [dict(zip(keys, values)) for values in [
    (.9, .2, .3, 0, 1, 1, None), (.9, 0, .4, .2, 2, 2, float("nan")),
    (.7, None, .1, .1, 3, 3, .4)]]
assert best_values(last, keys) == {keys[0]: .9, keys[1]: 0, keys[2]: .1, keys[3]: .2}
print("PASS: aligned candidates, separate baseline reports, metric directions and missing data")
