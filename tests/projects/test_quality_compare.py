"""Run via docker compose exec -T web python -B - < tests/projects/test_quality_compare.py."""
import random

from src.projects.quality import compare


def entry(index, pixel, bits, boxes="A"):
    return (1, index, None, dict(pixel=pixel, dhash=bits, boxes=boxes, issues={}))


def test_conflicting_labels():
    rows = [entry(i, "image", 0, label) for i, label in enumerate("AAB")]
    compare(rows)
    for _, _, _, item in rows:
        pair = item["issues"]["同图标注冲突"]
        assert item["boxes"] != rows[pair[1]][3]["boxes"]
        assert "完全重复" in item["issues"] and "近似帧" not in item["issues"]


def test_near_matches():
    rng = random.Random(286)
    values = [rng.getrandbits(64) for _ in range(200)]
    for value in values[:]:
        values.append(value ^ sum(1 << i for i in rng.sample(range(64), rng.randint(1, 10))))
    rows = [entry(i, str(i), bits) for i, bits in enumerate(values)]
    compare(rows)
    for i, bits in enumerate(values):
        expected = {j for j, candidate in enumerate(values) if i != j and (bits ^ candidate).bit_count() <= 5}
        item = rows[i][3]
        assert bool(expected) == ("近似帧" in item["issues"])
        if expected:
            other = item["issues"]["近似帧"][1]
            assert other in expected and item["distance"] == (bits ^ values[other]).bit_count()


if __name__ == "__main__":
    test_conflicting_labels()
    test_near_matches()
    print("PASS AAB conflict for all members and 400 dHash features vs exhaustive search")
