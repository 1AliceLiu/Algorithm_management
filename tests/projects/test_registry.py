"""Run in an isolated Compose web container with a new p0_test schema."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

assert os.environ["PGOPTIONS"] == "-c search_path=p0_test"
password = os.environ["ADMIN_PASSWORD"]
headers = {"Authorization": "Basic " + base64.b64encode(("admin:" + password).encode()).decode()}


def call(path, data=None, status=200, login=True):
    body = urlencode(data).encode() if data is not None else None
    req = Request(base + path, data=body, headers=headers if login else {})
    try:
        res = urlopen(req, timeout=5)
    except HTTPError as error:
        res = error
    with res:
        assert res.status == status, (path, res.status, status)
        return res.read().decode()


with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    path = "/home/lsb/demo"
    (p / "projects.json").write_text(json.dumps(dict(time="test", projects={
        path: dict(hints=["train.py"], rows=7, git="", title="Demo")})))
    code = """import uvicorn
from pathlib import Path
from src.projects import app
app.catalog = Path(%r)
uvicorn.run(app.app, port=0, access_log=False)""" % str(p / "projects.json")
    proc = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE, text=True)
    try:
        for line in proc.stderr:
            if "Uvicorn running on" in line:
                base = line.split()[4]
                break
        else:
            raise RuntimeError("test server failed")
        call("/", status=401, login=False)
        assert "Demo" in call("/scan")
        html = call("/new?path=" + path)
        token = re.search('name="token" value="([^"]+)"', html)[1]
        data = dict(code="demo", name="TestOne", path=path, owner="Team",
                    tasks="detect，track", status="研发中", token=token)
        call("/save", dict(data, token="bad"), 403)
        call("/save", dict(data, path="/home/lsb/../secret"), 400)
        call("/save", dict(data, path="/tmp/other"), 400)
        assert "TestOne" in call("/save", data)
        call("/save", dict(data, path=path + "/", code="other"), 409)
        assert "TestOne" in call("/?task=track&owner=Team&q=one")
        assert "TestOne" not in call("/?owner=Other")
        assert "TestOne" in call("/projects/1?edit=true")
        data.update(key=1, revision=1, name="Edited<script>")
        assert "Edited&lt;script&gt;" in call("/save", data)
        call("/save", data, 409)
        data.update(status="已归档", revision=2)
        assert "已归档" in call("/save", data)
        reimport = dict(token=token, action="reimport")
        call("/projects/1/history", reimport, 409)
        assert "Edited" in call("/?" + urlencode(dict(status="已归档")))
        assert "Edited" not in call("/?" + urlencode(dict(status="研发中")))
        assert "/projects/1?confirm=true" in call("/")
        assert "确认删除并退回候选" in call("/projects/1?confirm=true")
        route = "/projects/1/return"
        action = dict(token=token, revision=3)
        call(route, action, 401, login=False)
        call(route, dict(action, token="bad"), 403)
        call(route, dict(action, revision=2), 409)
        file = p / "projects.json"
        original = file.read_text()
        file.write_text(json.dumps(dict(time="test", projects={})))
        call(route, action, 409)
        assert "Edited" in call("/")
        file.write_text(original)
        assert "重新登记" in call(route, action)
        assert "Edited" not in call("/")
        call("/projects/1", status=404)
        call(route, action, 409)
        data.update(revision=4, status="维护中")
        call("/save", data, 409)
        html = call("/new?" + urlencode(dict(path=path)))
        assert 'name="restore"' in html and 'value="Team"' in html and "Edited&lt;script&gt;" in html
        assert "维护中" in call("/save", dict(data, restore="true"))
        assert "已登记" in call("/scan") and "Edited" in call("/projects/1")
        url = "/projects/1/history"
        assert "重新导入" in call(url)
        call(url, reimport, 401, login=False)
        call(url, dict(reimport, token="bad"), 403)
        call(url, reimport, 503)
        def preview():
            return re.search('name="digest" value="([^"]+)"', call(url))[1]

        snap = p / "imports.json"
        item = dict(line=2, directory="runs/demo", data=dict(run_id="abc", status="completed", model="test"),
                    files={}, metrics={}, parameters={}, figures={"labels.jpg": {"digest": "a" * 64}})
        source = dict(rows=[item, dict(line=3, error="列数异常")], sha256="test")
        def refresh():
            snap.write_text(json.dumps(dict(source="runs", projects={path: source})))

        refresh()
        detail = "/projects/1/results?uid=abc&line=2"
        call(detail, status=401, login=False)
        call(detail + "&image=bad", status=404)
        call("/projects/1/results?uid=unknown&line=2", status=404)
        page = call(detail)
        assert "混淆矩阵" in page and 'class="zoom"' in page and 'target="_blank"' not in page
        assert 'id="viewer"' in page and 'id="viewer"' in call(url)
        assert "showModal" in call("/viewer.js")
        first = dict(token=token, digest=preview())
        call(url, first, 401, login=False)
        call(url, dict(first, token="bad"), 403)
        item["data"]["model"] = "changed"
        refresh()
        call(url, first, 409)
        html = call(url, dict(token=token, digest=preview()))
        assert "已导入运行" not in html and "异常 1" in html and "跳过 1" in html
        assert "修订 1" in call("/projects/1/results?uid=abc&revision=1")
        item["metrics"]["score"] = 0.7
        refresh()
        update = dict(token=token, digest=preview())
        call(url, update)
        assert "修订 2" in call("/projects/1/results?uid=abc&revision=2")
        call(url, update, 409)
        # A new scan must supersede the old snapshot, even if only one of two runs changed.
        (p / "updates").mkdir()
        key = hashlib.sha256(path.encode()).hexdigest()
        other = dict(item, directory="runs/other", line=4, data=dict(item["data"], run_id="other"))
        source["rows"].append(other)
        refresh()
        compare = "/projects/1/compare"
        call(compare, login=False, status=401)
        call("/projects/999/compare", status=404)
        html = call(compare)
        a,b = re.findall('name="base" value="([0-9a-f]+)"', html)
        assert "仅参数与曲线" in call(f"{compare}?base={a}&candidate={b}")
        assert "不同的实验" in call(f"{compare}?base={a}&candidate={a}")
        assert "不可用" in call(f"{compare}?base=invalid&candidate={b}")
        assert "当前没有可选实验" in call(compare+"?task=unknown")
        source["rows"].append(dict(item, directory="runs/third", line=5,
                                   data=dict(item["data"], run_id="third"),
                                   metrics={"epochs.末轮": {"val/extra": 0.25}}))
        refresh()
        html = call(compare)
        assert html.count('type="checkbox" name="candidate"') == 3
        a,b,c = re.findall('name="base" value="([0-9a-f]+)"', html)
        multi = f"{compare}?base={a}&candidate={b}&candidate={c}"
        html = call(multi + f"&candidate={b}")
        assert html.count("<td>仅参数与曲线</td>") == 2 and html.count("<figure>") == 3
        assert html.count('id="evaluation"') == 1 and html.count('基线实验</small>') == 1
        assert '<strong>0.25</strong>' not in html
        assert "val/extra" in html and "0.25" in html
        assert f"?base={b}&amp;candidate={a}&amp;candidate={c}" in html
        assert len(re.findall('name="candidate"[^>]*checked', html)) == 2
        assert "至少一个" in call(f"{compare}?base={a}")
        assert "不同的实验" in call(multi + f"&candidate={a}")
        assert "不可用" in call(multi + "&candidate=invalid")
        call(compare + "?levels=invalid", status=409)
        call(compare + "?levels=" + a, login=False, status=401)
        assert json.loads(call(compare + "?levels=" + a))[a] == "当前基线"
        old_rows = source["rows"]
        source["rows"] = [dict(row, data=dict(row["data"], task="detect"), splits={"验证集": val},
                               metrics={"epochs.末轮": {"metrics/mAP50(B)": idx / 10}})
                          for idx, (row, val) in enumerate(zip((item, other, old_rows[-1]), ("/v", None, "/v")))]
        refresh()
        x,y,z = re.findall('name="base" value="([0-9a-f]+)"', call(compare))
        levels = json.loads(call(compare + "?levels=" + x))
        assert levels[z] == "参考对比" and levels[y] == "仅参数与曲线"
        page = call(f"{compare}?base={x}&candidate={y}&candidate={z}")
        assert "+20.000 个百分点" in page and "退化" not in page
        assert "<td>参考对比</td>" in page
        for explanation in ("验证集相同", "配置测试集待核实", "报告中的实际测试路径",
                            "未采用严格对比的原因", "无法直接比较", "尚未核验",
                            "灰底表示", "取各自 results.csv", "选定基线后"):
            assert explanation not in page
        assert "仅参数与曲线" in page and "末轮验证" in page
        assert "<strong>0.2</strong>" in page and "<strong>0.1</strong>" not in page
        source["rows"] = old_rows
        refresh()
        assert "一个基线" in call(multi + f"&base={c}")
        source["rows"].pop()
        refresh()
        print("PASS: comparison access, filtering, multiple candidates, swap and invalid selections")
        with socket.socket(socket.AF_UNIX) as listener, ThreadPoolExecutor() as pool:
            listener.bind(str(p / "reimport.sock"))
            listener.listen()
            listener.settimeout(5)
            def rescan():
                request = pool.submit(call, url, reimport)
                with listener.accept()[0] as connection:
                    assert connection.makefile("rb").readline() == (key + "\n").encode()
                    raw = json.dumps(dict(source="runs", projects={path: source})).encode()
                    (p / "updates" / (key + ".json")).write_bytes(raw)
                    connection.sendall(hashlib.sha256(raw).hexdigest().encode() + b"\n")
                return request.result()

            assert "批次 #3 已完成" in rescan()
            item["line"] = 5
            item["data"]["index_line"] = 12
            assert "未创建导入批次" in rescan()
            item["figures"] = {}
            assert "原有图表不可用" in rescan()
            item["figures"] = other["figures"]
            item["metrics"] = {"score": 0.8}
            html = rescan()
            assert "批次 #4 已完成" in html and "更新 1" in html and "跳过 1" in html
            assert "未创建导入批次" in rescan()
            call("/projects/1/results?uid=abc&revision=3")
            call("/projects/1/results?uid=other&revision=2", status=404)
        print("PASS: reimport, unchanged rows, changed-only revisions and no empty batches")
        source["rows"].pop()
        item["data"]["model"] = "other"
        refresh()
        assert "冲突 1" in call(url) and "确认导入" not in call(url)
        item.update(data=dict(run_id="runs/detect/train", index_id="abc", status="completed"))
        refresh()
        assert "冲突 1" in call(url) and "确认导入" not in call(url)
        source["rows"] = []
        refresh()
        assert "实验目录 0 个" in call(url)
        call("/projects/1/results?uid=abc&revision=1", status=404)
        print("PASS: import authorization, stale preview, revisions, duplicate, error and conflict")
        print("PASS: registry, archive, confirmation, auth, stale requests, missing path rollback, return and re-register")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
