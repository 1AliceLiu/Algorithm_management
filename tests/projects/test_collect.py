import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

collect = runpy.run_path("tools/collect.py")["collect"]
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
    run = root / "run/detect/train"
    run.mkdir(parents=True)
    (run.parent / "empty").mkdir()
    (run.parent / "link").symlink_to(root)
    (run / "args.yaml").write_text("model: local\nepochs: 20\ndata: d\n")
    (run / "results.csv").write_text(" epoch, loss\n1,0.4\n")
    (exp / "summary.json").write_text('{"experiment_id":"a","run_dir":"runs/detect/train","epochs_completed":3}')
    assert "index_id" not in collect(root)["rows"][1]["data"]
    collect.__globals__["MIGRATED"][str(root / "runs/detect/train")] = str(run)
    result = collect(root)
    empty, a = result["rows"]
    assert empty["files"]["config"]["state"] == "不存在"
    assert a["parameters"]["epochs_completed"] == 3 and a["data"]["dataset"] == "d"
    assert result["index_count"] == 5 and "model" in a["conflict"]
    assert a["data"]["model"] == "local" and a["data"]["index_id"] == "a"
    assert a["data"]["run_id"] == "run/detect/train"
    assert a["metrics"]["逐轮"] == [{"epoch": 1, "loss": 0.4}]
    assert len(result["warnings"]) == 4
    assert result == collect(root)
    (exp / "summary.json").write_text('{"run_dir":"runs/detect/train","run_id":"wrong"}')
    assert "error" in collect(root)["rows"][1]
    (exp / "index.csv").unlink()
    assert len(collect(root)["rows"]) == 2
    run.parent.rename(root / "old")
    (root / "run/detect").symlink_to(root / "old")
    try:
        collect(root)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted symlink")
    print("PASS: directory discovery, metadata, isolation, symlinks, missing and unsafe evidence")
