import hashlib
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

module = runpy.run_path("tools/collect.py")
collect = module["collect"]
with TemporaryDirectory() as d:
    root = Path(d).resolve()
    exp = root / "experiments"
    exp.mkdir()
    (exp / "link.json").symlink_to(root / "other.json")
    (root / "other.json").write_text('{"metrics":{"loss":1}}')
    (exp / "summary.json").write_text('{"experiment_id":"a","run_id":"native","epochs_completed":3}')
    (exp / "index.csv").write_text(
        "run_id,model,data,status,summary,results\n"
        "a,net,d,completed,experiments/summary.json,\n"
        "b,net,d,completed,experiments/link.json,\n"
        ",net,d,completed,,runs/train/results.csv\n"
        ",net,d,completed,,\n"
        "c,net,d,completed,token=hidden,\n")
    run = root / "runs/detect/train"
    run.mkdir(parents=True)
    (run.parent / "empty").mkdir()
    (run.parent / "link").symlink_to(root)
    (run / "args.yaml").write_text("model: local\nepochs: 20\ndata: d\n")
    (run / "results.csv").write_text(" epoch, loss\n1,0.4\n")
    (exp / "summary.json").write_text('{"experiment_id":"a","run_dir":"runs/detect/train","epochs_completed":3}')
    assert not collect(root)["rows"]
    (run / "results.png").touch()
    (run.parent / "empty/results.png").symlink_to(run / "results.png")
    direct = root / "runs/direct"
    direct.mkdir()
    (direct / "result.png").touch()
    assert len(collect(root)["rows"]) == 1
    (direct / "results.png").touch()
    result = collect(root)
    a, other = result["rows"]
    assert other["directory"] == "runs/direct" and other["files"]["curve"]["path"] == "runs/direct/results.png"
    assert other["files"]["config"]["state"] == "不存在"
    assert a["parameters"]["epochs_completed"] == 3 and a["data"]["dataset"] == "d"
    assert result["index_count"] == 5 and "model" in a["conflict"]
    assert a["data"]["model"] == "local" and a["data"]["index_id"] == "a"
    assert a["data"]["run_id"] == "runs/detect/train"
    assert a["metrics"]["逐轮"] == [{"epoch": 1, "loss": 0.4}]
    assert len(result["warnings"]) == 4
    assert result == collect(root)
    (exp / "summary.json").write_text('{"run_dir":"runs/detect/train","run_id":"wrong"}')
    assert "error" in collect(root)["rows"][0]
    (exp / "index.csv").unlink()
    assert len(collect(root)["rows"]) == 2
    (run / "results.png").unlink()
    assert [r["directory"] for r in collect(root)["rows"]] == ["runs/direct"]
    args = direct / "args.yaml"
    ref = "runs/detect/base/weights/best.pt"
    for prefix in ("", "./", str(root)+"/", "/workspace/", f"/workspaces/{root.name}/"):
        assert module["initial_weight"](root, dict(model=prefix+ref)) == ref
    for path in ("../"+ref, "model.yaml", "https://example.org/net.pt", None):
        assert not module["initial_weight"](root, dict(model=path))
    args.write_text(f"model: net.yaml\npretrained: {ref}\n")
    assert collect(root)["contexts"]["runs/direct"]["initial_weight"] == ref
    args.write_text(f"model: {ref}\nresume: runs/direct/weights/last.pt\n")
    ctx = collect(root)["contexts"]["runs/direct"]
    assert ctx["resumed"] and ctx["initial_weight"] == "runs/direct/weights/last.pt"
    args.write_text("name: demo\ndata: labels.yaml\n")
    labels = root / "labels.yaml"
    labels.write_text("nc: 2\nnames: {1: helmet, 0: head}\n")
    ctx = collect(root)["contexts"]["runs/direct"]
    assert ctx["run_name"] == "demo" and ctx["classes"] == "0: head, 1: helmet"
    labels.write_text("names: {1: helmet}\n")
    assert "classes" not in collect(root)["contexts"]["runs/direct"]
    meta = direct / "experiment.json"
    meta.write_text('{"run_name":"other","class_order":["cat","dog"]}')
    assert "classes" not in collect(root)["contexts"]["runs/direct"]
    meta.write_text('{"run_name":"direct","class_order":["cat","dog"]}')
    assert collect(root)["contexts"]["runs/direct"]["classes"] == "0: cat, 1: dog"
    args.write_text("single_cls: true\ndata: labels.yaml\n")
    assert "classes" not in collect(root)["contexts"]["runs/direct"]
    for f in (args, labels, meta):
        f.unlink()
    weights = direct / "weights"
    weights.mkdir()
    best = weights / "best.pt"
    ref = hashlib.sha256(b"runs/direct/weights/best.pt").hexdigest()
    check = module["checkpoint"]
    assert check(root, ref)["status"] == "文件缺失"
    best.write_bytes(b"abc")
    measured = check(root, ref)
    assert measured["size"] == 3 and measured["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert check(root, ref) == measured
    best.write_bytes(b"xyz")
    assert check(root, ref)["sha256"] != measured["sha256"]
    from unittest.mock import patch
    original_read = os.read
    def mutate(fd, limit):
        chunk = original_read(fd, limit)
        if chunk:
            best.write_bytes(b"x")
        return chunk
    with patch("os.read", side_effect=mutate):
        assert check(root, ref)["status"] == "读取期间文件变化"
    best.unlink()
    best.symlink_to(exp / "summary.json")
    assert "sha256" not in check(root, ref)
    best.unlink()
    assert "sha256" not in check(root, "../../other")
    print("PASS: checkpoint size, content, concurrent change, symlink, missing file and unknown key")
    (root / "eval.yaml").write_text("test: images/test\n")
    test = direct / "test_metrics.json"
    for split, data, valid in [("test", "/workspace/eval.yaml", True), ("val", "eval.yaml", False),
                               ("test", "../eval.yaml", False), ("test", "missing.yaml", False)]:
        test.write_text(json.dumps(dict(weights="runs/direct/weights/best.pt", data=data, split=split,
                                        overall={"metrics/mAP50(B)": 0.5})))
        ctx = collect(root)["contexts"]["runs/direct"]
        assert ctx.get("test_path") == (str(root / "images/test") if valid else None)
    test.write_text(json.dumps(dict(weights="runs/direct/results.csv", data="eval.yaml", split="test")))
    assert "test_path" not in collect(root)["contexts"]["runs/direct"]
    test.unlink()
    folder = exp / "final_eval_20270101"
    (folder / "test_lists").mkdir(parents=True)
    (folder / "protocol.md").write_bytes(b"fixed")
    spec = dict(eval_params=dict(conf=0.1, iou=0.5, imgsz=640, max_det=300), match_iou=0.5,
                detection_conf_for_subset_metrics=0.3, class_names=["head", "helmet"],
                list_sha256={"test.csv": "b" * 64})
    manifest = folder / "test_lists/manifest.json"
    report = folder / "eval_A.json"
    context = {"runs/direct": {"best_hash": "a" * 64}}
    for conf, classes, weight, valid in [(0.1, ["head", "helmet"], "a", True),
                                         ("unknown", ["head", "helmet"], "a", False),
                                         (0.1, ["helmet", "head"], "a", False),
                                         (0.1, ["head", "helmet"], "z", False)]:
        spec["eval_params"]["conf"] = conf
        manifest.write_text(json.dumps(spec))
        doc = dict(spec, model="runs/direct/weights/best.pt", model_sha256=weight * 64,
                   test_lists_manifest=str(manifest), class_names=classes, metrics={"old_scene_mAP50": 0.5},
                   protocol_sha256=hashlib.sha256(b"fixed").hexdigest(),
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
        report.write_text(json.dumps(doc))
        context["runs/direct"].pop("reports", None)
        module["final_reports"](root, context)
        assert ("reports" in context["runs/direct"]) == valid
    cwd = Path.cwd()
    try:
        os.chdir(root)
        Path("runtime/updates").mkdir(parents=True)
        Path("runtime/figures").mkdir()
        Path("runtime/projects.json").write_text(json.dumps({"projects": {str(root): {}}}))
        key = hashlib.sha256(str(root).encode()).hexdigest()
        try:
            module["refresh_one"]("../outside")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted uncatalogued path")
        digest = module["refresh_one"](key)
        raw = Path("runtime/updates", key + ".json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        assert list(json.loads(raw)["projects"]) == [str(root)]
    finally:
        os.chdir(cwd)
    run.parent.parent.rename(root / "old")
    (root / "runs").symlink_to(root / "old")
    try:
        collect(root)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted symlink")
    print("PASS: directory discovery, metadata, isolation, symlinks, missing and unsafe evidence")
