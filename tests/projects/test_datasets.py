"""Integration checks on a disposable P1 instance after the B001 browser test (see P1_stage/README.md)."""
import base64
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

fixture = Path(os.environ["P11_TEST_FIXTURE"]).resolve()
assert fixture.name == "fixture" and (fixture / "catalog/projects.json").read_text().find("Helmet Test") >= 0
auth = "Basic " + base64.b64encode(b"admin:isolated-browser").decode()
root = "/projects/1/datasets"
route = root + "/1/batches/"


def call(path, form=None, status=200, login=True):
    req = Request("http://127.0.0.1:18157" + path, headers={"Authorization": auth} if login else {},
                  data=urlencode(form).encode() if form else None)
    try:
        res = urlopen(req, timeout=12)
    except HTTPError as err:
        res = err
    with res:
        assert res.status == status, (path, res.status, status)
        return res.read().decode()


def hidden(html):
    return {k: unescape(v) for k, v in re.findall(r'type="hidden" name="(\w+)" value="([^"]*)"', html)}


call(root, login=False, status=401)
page = call(root)
assert "Helmet Test" in page and "B001 · R2" in page
identity = {k: hidden(page)[k] for k in ("token", "revision")}
data = dict(identity, source_id="S01", manifest_id="B001", purpose="训练", external_id="B001",
            start="2027-01-01T00:00:00+08:00", end="2027-01-01T23:59:59+08:00", sampling="25fps", spec="v1")
call("/projects/2/datasets/1/batches/1", status=404)
call(route + "preview", dict(data, token="invalid"), 403)
call(route + "preview", dict(data, manifest_id="../B001"), 422)
call(route + "preview", dict(data, purpose="unknown"), 403)
call(route + "preview", dict(data, source_id="S99"), 403)
call(route + "preview", dict(data, start="2027-01-01"), 422)
form = hidden(call(route + "preview", data))
call(route + "confirm", dict(form, sampling="tampered"), 409)
call(route + "confirm", dict(form, expires=0), 409)
path = fixture / "sources/sources.json"
original = path.read_text()
try:
    path.write_text("[]")
    assert "B001" not in call(root)
    call(route + "1", status=403)
    call(route + "confirm", form, 403)
    grants = json.loads(original)
    grants[0]["retention"] = "2d"
    path.write_text(json.dumps(grants))
    call(route + "1", status=403)
    approval = hidden(call(root))["approval"]
    call(root + "/1/sources", dict(identity, source_id="S01", approval=approval))
    call(route + "confirm", form, 409)
    assert "查看原批次" in call(route + "preview", data)
finally:
    path.write_text(original)
call(root + "/1/sources", dict(identity, source_id="S01", approval=hidden(call(root))["approval"]))
print("PASS auth, CSRF, project isolation, invalid input, revocation, renewal and stale confirmation")
label = fixture / "sources/1/S01/labels/02.txt"
old = label.read_bytes()
try:
    label.write_bytes(b"0 0.5 0.5 0.6 0.3\n")
    changed = hidden(call(route + "preview", dict(data, external_id="B002")))
    call(route + "confirm", changed, 409)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pages = list(pool.map(lambda _: call(route + "confirm", dict(changed, confirm_change="yes")), range(2)))
    assert all("B002 · R1" in p for p in pages)
finally:
    label.write_bytes(old)
replay = call(route + "preview", data)
assert "M02 · R2" in replay and "M02 · R3" not in replay and "查看原批次" in replay
assert "B001 · R2" in call(route + "confirm", hidden(replay))
print("PASS explicit confirmation, double submit, replay across batches")
card = dict(key=1, code="helmet", name="Helmet Test", owner="tester", path="/demo", tasks="detect")
call("/save", dict(identity, **card, status="已归档"))
assert "创建数据集" not in call(root) and "B001 · R1" in call(route + "1")
call(route + "confirm", form, 409)
call("/projects/1/return", dict(identity, revision=2))
call(root, status=404)
call("/save", dict(identity, **card, revision=3, status="研发中", restore="true"))
call(route + "1", status=403)
call(route + "confirm", form, 409)
assert "B001" not in call(root)
print("PASS archive read-only, return, restore requires renewed source registration")
