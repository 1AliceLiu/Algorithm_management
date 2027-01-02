"""Run in the web image via python -B - < tests/projects/test_splits.py."""

from copy import deepcopy
from src.projects.splits import allocate, original, PROFILES


def row(n, **kw):
    return dict(source_id="one", source_key=str(n), image_ref=str(n) + ".jpg", **kw)


def run(rows, code="helmet", previous=None):
    _, extra, gap = PROFILES[code]
    plan = dict(
        extra=extra,
        gap=gap,
        seed=42,
        base=dict(train=80, val=10, test=10),
        append=dict(train=80, val=20, test=0),
    )
    return allocate(code, plan, previous or [], rows, previous is not None)


assert original("D/train/images/a.jpg", "D") == "train"
assert original("common_test/images/a.jpg", "D") == "test"
assert original("D/previous/val/images/a.jpg", "D") is None
assert original("C/train/images/a.jpg", "D") is None
assert original("valid/images/a.jpg", "") == "val"
rows = [row(x) for x in range(100)]
again = deepcopy(rows)
assert run(rows) == dict(train=80, val=10, test=10)
run(again)
assert rows == again
child = [row(x) for x in range(100, 150)]
assert run(child, previous=rows) == dict(train=40, val=10)
assert rows == again
old = [row("x", pixel="pixel", lock="test")]
run(old)
new = [row("b", pixel="pixel"), row("z", block="缺少标注"), row("a", lock="test")]
assert run(new, previous=old) == dict(hold=3)
assert new[0]["reason"] == "测试集保护"
locked = [
    row("cam1_20270101_000000_1", lock="test"),
    row("cam1_20270101_000100_2", lock="train"),
]
assert run(locked) == dict(test=1, train=1)
assert all(r["risk"] == "跨集合关联" for r in locked)
same = dict(
    row("other"), source_id="other", image_ref="image/" + locked[0]["image_ref"]
)
assert run([same], previous=locked) == dict(hold=1)
assert same["reason"] == "与历史图片同名"
links = [
    row(1, video_id="a"),
    row(2, video_id="a", event_id="b"),
    row(3, event_id="b"),
    row(4, parent_key="3"),
]
run(links)
assert len({r["group_id"] for r in links}) == 1
near = [row(i, pixel=str(i), dhash=h) for i, h in enumerate([0, 31, 1023])]
run(near)
assert len({r["group_id"] for r in near}) == 1 and all(r["near"] for r in near)
for code, names in [
    ("helmet", ["cam1_20270101_000000_1", "cam1_20270101_000430_2"]),
    ("huawei", ["a_cam222", "b_cam222"]),
    ("ppeVest", ["a", "a_aug1"]),
]:
    items = [row(s) for s in names]
    run(items, code)
    assert items[0]["group_id"] == items[1]["group_id"]
print(
    "PASS variants, immutable append, proportions, protected test, grouping, near matches, reproducibility"
)
