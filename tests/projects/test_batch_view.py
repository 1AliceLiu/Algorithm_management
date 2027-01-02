"""Run in the web image with python -B - < tests/projects/test_batch_view.py."""
from src.projects.batch_view import batch_row, collection_info

source = {"snapshot": "S1", "folder": "data/cam0021"}
row = dict(outcome="隔离", quarantine="目录索引 · 待核实", issues=[],
           image_ref="images/20261231_235959_frame_0000.jpg")
view = batch_row(row, source, False)
assert view["outcome"] == "待收录" and "quarantine" not in view
assert view["collection"] == [
    ("采集时间", "2026-12-31 23:59:59", "文件名推断"),
    ("摄像头", "cam0021", "目录推断"), ("帧号", "0000", "文件名推断")]
assert batch_row(row, source, True)["outcome"] == "已收录"
assert row["outcome"] == "隔离" and "collection" not in row
bad = dict(row, issues=["格式错误"])
held = dict(row, quarantine="历史测试覆盖待核实")
assert batch_row(bad, source, True)["outcome"] == "异常"
assert batch_row(held, source, True)["outcome"] == "隔离"
assert batch_row(held, {}, False)["quarantine"] == held["quarantine"]
assert batch_row(row, {}, False)["outcome"] == "隔离"
assert not collection_info(dict(image_ref="cam1/cam2_20260230_121212_123456.jpg"), "")
assert not collection_info(dict(image_ref="images/abc_123456.jpg", camera_id=" "), "")
assert not collection_info(dict(image_ref="images/0.jpg"), "dataset_20260101_120000")
assert not collection_info(dict(image_ref="20260101_120000_20260102_130000.jpg"), "")
assert collection_info(dict(image_ref="video1_clip2_event3.png"), "") == [
    ("视频", "video1", "文件名推断"), ("片段", "clip2", "文件名推断"), ("事件", "event3", "文件名推断")]
assert collection_info(dict(image_ref="cam3_frame9.jpg", camera_id="A", frame_no=0), "") == [
    ("摄像头", "A", "清单"), ("帧号", 0, "清单")]
print("PASS inventory preview, replay, issues, quarantine, collection metadata and conflicts")
