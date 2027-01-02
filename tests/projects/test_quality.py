"""Run on stdin in the dataset-worker image."""

from quality_scan import labels, image_features, inspect_rows
from quality_accel import Accelerator
from PIL import Image
from io import BytesIO

issues = []
labels(
    b"0 .5 .5 .2 .2\n0 .5 .5 .2 .2\n2 .5 .5 .1 .1\n0 nan .5 .1 .1\n0 .1 .5 .4 .1",
    2,
    lambda *args: issues.append(args),
)
assert issues == [("重复框", 2), ("类别无效", 3), ("检测框格式错误", 4), ("检测框越界", 5)]
labels(b"  ", 1, lambda *args: issues.append(args))
assert issues[-1] == ("空标待确认",)
edges = []
labels(
    b"0 .9 .5 .20 .1\n0 .900000000000000005 .5 .2 .1\n0 .099999 .5 .2 .1\n0 .099998 .5 .2 .1",
    1,
    lambda *args: edges.append(args),
)
assert edges == [("边界微量越界", 2), ("边界微量越界", 3), ("检测框越界", 4)]
print("PASS exact decimal edges, rounding, threshold and beyond")
row = dict(line=1, source_key="one", image_ref="images/1.jpg", label_ref="")
result = list(inspect_rows([{"rows": [row]}], {"snapshot": "snap", "task": "detect"}, None, 2, None))
assert result[0]["rows"][0]["issues"] == {"标注缺失": []}
assert not result[0]["rows"][0]["full"] and result[-1]["bytes"] == 0
buf = BytesIO()
Image.new("RGB", (13, 17)).save(buf, "PNG")
f = image_features(buf.getvalue())
assert f["dhash"] == 0 and f["size"] == (13, 17)
print("PASS YOLO lines, missing vs empty, non-finite, duplicate, index-only, RGB and dHash")


def scan(image, label, previous=None):
    files = {"1/a/images/a.png": image, "1/a/labels/a.txt": label}
    grant = {"source_id": "a", "project_id": 1}
    ref = dict(row, image_ref="images/a.png", label_ref="labels/a.txt")
    parts = list(
        inspect_rows(
            [{"rows": [ref]}], grant, True, 2, lambda path, *_: files[path], {"1": previous or {}}, "cpu"
        )
    )
    return parts[0]["rows"][0], (parts[-1]["image_hits"], parts[-1]["label_hits"])


other = BytesIO()
Image.new("RGB", (17, 17), "red").save(other, "PNG")
original = buf.getvalue()
invalid = b"1 .9 .5 .4 .1"
valid = b"0 .5 .5 .1 .1"
base, _ = scan(original, invalid)
prior = dict(base, label_issues=base["issues"])
for img, txt, hits in [
    (original, invalid, (1, 1)),
    (other.getvalue(), invalid, (0, 1)),
    (original, valid, (1, 0)),
    (other.getvalue(), valid, (0, 0)),
    (original, b"", (1, 0)),
    (b"damaged", invalid, (0, 1)),
]:
    actual, used = scan(img, txt, prior)
    assert actual == scan(img, txt)[0] and used == hits
assert (
    "pixel"
    not in list(inspect_rows([{"rows": [row]}], {"snapshot": "snap"}, None, 2, None, {"1": prior}))[0]["rows"][
        0
    ]
)


class Busy:
    def available(self, uuid):
        return False

    def release_workspace(self):
        pass


accel = Accelerator("cpu")
accel.gpu = Busy()
assert image_features(original, accel) == image_features(original) and accel.deferred == 1
print("PASS independent image/label invalidation, stale bad file, no access and GPU backoff")
