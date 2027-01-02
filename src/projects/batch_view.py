"""Display approved metadata without changing import decisions or sample identity."""
import re
from datetime import datetime

FIELDS = dict(captured_at="采集时间", camera_id="摄像头", video_id="视频", clip_id="片段",
              event_id="事件", frame_no="帧号", parent_key="父样本", transform="变换")
TOKEN = re.compile(r"(?:^|[/_.-])(?:(20[0-9]{6}[_-][0-9]{6})|"
                   r"((cam(?:era)?|video|clip|event|frame)[_-]?([0-9]+)))(?=$|[/_.-])", re.I)


def collection_info(row, folder):
    paths, _, name = row.get("image_ref", "").rpartition("/")
    hints = {}
    for text, origin in ((folder + "/" + paths, "目录推断"), (name, "文件名推断")):
        for stamp, token, kind, number in TOKEN.findall(text):
            if stamp:
                if origin == "目录推断":
                    continue
                try:
                    value = datetime.strptime(stamp.replace("-", "_"), "%Y%m%d_%H%M%S").isoformat(" ")
                except ValueError:
                    continue
                key = "captured_at"
            else:
                kind = kind.lower()
                key = {"cam": "camera_id", "frame": "frame_no"}.get(kind, kind + "_id")
                value = number if key == "frame_no" else token
            hints.setdefault(key, {})[value] = origin
    fields = []
    for key, label in FIELDS.items():
        raw = row.get(key)
        if raw is not None and str(raw).strip():
            fields.append((label, raw, "授权配置" if key == "transform" else "清单"))
        elif len(hints.get(key, {})) == 1:
            fields.append((label, *next(iter(hints[key].items()))))
    return fields


def batch_row(row, source, recorded):
    item = dict(row, collection=collection_info(row, source.get("folder", "")))
    if "snapshot" in source and row.get("quarantine") == "目录索引 · 待核实" and row["outcome"] == "隔离":
        item.pop("quarantine")
        item["outcome"] = "异常" if row["issues"] else "已收录" if recorded else "待收录"
    return item
