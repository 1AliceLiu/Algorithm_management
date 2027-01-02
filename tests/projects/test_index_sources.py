"""Run on the host via python3 -I -B tests/projects/test_index_sources.py."""
import csv
import json
import runpy
import tempfile
from pathlib import Path

index = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/index_sources.py"))
with tempfile.TemporaryDirectory() as work:
    path = Path(work)
    root = path / "dataset"
    (root / "train/images").mkdir(parents=True)
    (root / "train/labels").mkdir()
    image = root / "train/images/a.jpg"
    image.touch()
    (root / "train/labels/a.txt").touch()
    (root / "train/images/link.jpg").symlink_to(image)
    (root / "data.yaml").write_text("names: [cat, dog]\n")
    (root / "data.split.yaml").write_text("train: train.txt\nval: val.txt\ntest: test.txt\n")
    (root / "README.md").write_text("## 数据变更\n## 2026-11-26 清洗\n密码 token 2026-12-22")
    for split in ("train", "test"):
        (root / (split + ".txt")).touch()
    (root / "val.txt").write_text("./train/images/a.jpg\n")
    p = dict(id=1, code="abc", host="ESGAIserver", revision=1)
    def build(name):
        return index["source"](p, root, "dataset", path / name, "2027-01-01T10:00:00Z", [])
    a = build("one")
    assert a["classes"] == ["cat", "dog"] and a["annotations"] == {".txt": 1}
    assert a["count"] == a["links"] == 1 and not a["history_checked"]
    assert a["docs"][0]["changes"] == ["2026-11-26 清洗", "数据变更"]
    data = next((path / "one").rglob("*.csv"))
    row, = csv.DictReader(data.open())
    assert row["label_ref"] == "train/labels/a.txt" and row["requested_split"] == "val"
    assert row["captured_at"] == "" and row["camera_id"] == ""
    assert a["manifests"] == build("two")["manifests"]
    (root / "test.txt").write_text("./train/images/a.jpg\n")
    try:
        build("bad")
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting split accepted")
    print("PASS classification, links, README, timestamps, pairing, split precedence, replay and conflict")
