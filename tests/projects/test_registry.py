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
        print("PASS: registry, archive, confirmation, auth, stale requests, missing path rollback, return and re-register")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
