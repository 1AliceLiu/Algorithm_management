"""Run in an isolated Compose web container with a new p0_test schema."""
import base64
import json
import os
import re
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
        def preview():
            return re.search('name="digest" value="([^"]+)"', call(url))[1]

        snap = p / "imports.json"
        item = dict(line=2, data=dict(run_id="abc", status="completed", model="test"),
                    files={}, metrics={}, parameters={})
        source = dict(rows=[item, dict(line=3, error="列数异常")], sha256="test")
        def refresh():
            snap.write_text(json.dumps(dict(source="run/detect", projects={path: source})))

        refresh()
        detail = "/projects/1/results?uid=abc&line=2"
        call(detail, status=401, login=False)
        call(detail + "&image=bad", status=404)
        call("/projects/1/results?uid=unknown&line=2", status=404)
        assert "混淆矩阵" in call(detail)
        first = dict(token=token, digest=preview())
        call(url, first, 401, login=False)
        call(url, dict(first, token="bad"), 403)
        item["data"]["model"] = "changed"
        refresh()
        call(url, first, 409)
        html = call(url, dict(token=token, digest=preview()))
        assert "已导入运行 · 1" in html and "异常 1" in html and "跳过 1" in html
        assert "修订 1" in call("/projects/1/results?uid=abc&revision=1")
        item["metrics"]["score"] = 0.7
        refresh()
        update = dict(token=token, digest=preview())
        assert "修订 2" in call(url, update)
        call(url, update, 409)
        item["data"]["model"] = "other"
        refresh()
        assert "冲突 1" in call(url) and "确认导入" not in call(url)
        item.update(data=dict(run_id="run/detect/train", index_id="abc", status="completed"))
        refresh()
        assert "冲突 1" in call(url) and "确认导入" not in call(url)
        print("PASS: import authorization, stale preview, revisions, duplicate, error and conflict")
        print("PASS: registry, archive, confirmation, auth, stale requests, missing path rollback, return and re-register")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
