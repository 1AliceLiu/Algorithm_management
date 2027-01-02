"""Run in the dedicated worker image (python -B - < tests/projects/test_dataset_worker.py)."""
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import dataset_worker as w
from PIL import Image
from fastapi import HTTPException


with tempfile.TemporaryDirectory() as tmp:
    w.ROOT = Path(tmp)
    root = w.ROOT / "1/S1"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    Image.new("RGB", (24, 36)).save(root / "images/a.jpg")
    (root / "images/link.jpg").symlink_to("a.jpg")
    (root / "images/bad.jpg").write_bytes(b"damaged")
    (root / "labels/a.txt").write_bytes(b"")
    grant = dict(project_id=1, revision=1, dataset="abc", source_id="S1", users=["admin"], purposes=["test"],
                 host="ESGAIserver", approved_by="tester", deletion_owner="tester", retention="1d",
                 history_checked=True, expires="2099-01-01T00:00:00Z", manifests={"batch": None},
                 transforms={"B": "flip", "C": "flip"})
    inputs = ["A,a,", "B,a,C", "C,a,B", "D,a,X", "E,link,", "F,../x,", "G,bad,", "H,a,", "H,a,"]
    csv = root / "batch.csv"
    csv.write_text(",".join(w.COLUMNS) + "\n" + "".join(
        f"{k},images/{f}.jpg,labels/a.txt,cam,,,,2027-01-01T08:00:00+08:00,,day,{parent},val\n"
        for k, f, parent in (x.split(",") for x in inputs)) + "bad,line\n")

    def scan(status=200, **changes):
        (w.ROOT / "sources.json").write_text(json.dumps([dict(grant, **changes)]))
        try:
            result = w.scan(1, 1, "abc", "S1", "batch", "test", datetime(2026, 1, 1, tzinfo=timezone.utc),
                            datetime(2028, 1, 1, tzinfo=timezone.utc))
        except HTTPException as e:
            assert e.status_code == status, e
            return
        assert status == 200
        return result["rows"]

    rows = scan()
    assert len(rows) == 10 and rows[0]["image"]["size"] == [24, 36] and rows[0]["label"]["empty"]
    assert not rows[0]["issues"] and all(r["issues"] for r in rows[1:])
    assert "image" not in rows[4] and not rows[5]["image_ref"] and rows[-1]["line"] == 11
    assert "摘要不符" in scan(file_hashes={"images/a.jpg": "0"*64})[0]["issues"][0]
    assert all("image" not in r and r["quarantine"] for r in scan(history_checked=False))
    scan(409, manifests={"batch": "0"*64})
    csv.write_text("bad")
    scan(403, users=[])
    scan(403, expires="2000-01-01T00:00:00Z")
    scan(422)
    print("PASS paths, links, decode, hashes, duplicates, parent graph, isolation, expired and malformed input")

    folder = w.ROOT / "snapshot/1/S1"
    folder.mkdir(parents=True)
    parts = {}
    for code, keys in (("part-0001", ["a", "b"]), ("part-0002", ["c"])):
        data = (",".join(w.COLUMNS) + "\n" + "".join(
            f"{key},images/{key}.jpg,labels/{key}.txt,,,,,,,,,\n" for key in keys)).encode()
        (folder / (code + ".csv")).write_bytes(data)
        parts[code] = w.sha(data)
    directory = dict(snapshot="snapshot", project_id=1, source_id="S1", count=3, manifests=parts)
    rows = [r for group in w.directory_parts(directory, 0, 0) for r in group["rows"]]
    assert [r["line"] for r in rows] == [1, 2, 3]
    assert rows[-1]["origin_line"] == 2 and rows[-1]["origin"] == "part-0002"
    assert all(r["outcome"] == "隔离" for r in rows)
    assert [r for group in w.directory_parts(directory, 1, 2) for r in group["rows"]] == rows[1:]
    for bad, status in ((dict(directory, count=4), 409), (dict(directory, count=2), 422)):
        try:
            list(w.directory_parts(bad, 0, 1))
        except HTTPException as e:
            assert e.status_code == status
        else:
            raise AssertionError("inconsistent source count accepted")
    (folder / "part-0002.csv").write_bytes(b"changed")
    try:
        list(w.directory_parts(directory, 0, 1))
    except HTTPException as e:
        assert e.status_code == 409
    else:
        raise AssertionError("corrupt part outside preview window accepted")
    print("PASS full validation, global and physical line numbers, paging, corrupt tail and count mismatch")
