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


def call(path, data=None, status=200, login=True, same_origin=False):
    body = urlencode(data).encode() if data is not None else None
    req = Request(base + path, data=body, headers=headers if login else {})
    if same_origin:
        req.add_header("Sec-Fetch-Site", "same-origin")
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
    def start():
        proc = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE, text=True)
        for line in proc.stderr:
            if "Uvicorn running on" in line:
                return proc, line.split()[4]
        raise RuntimeError("test server failed")

    proc, base = start()
    try:
        call("/", status=401, login=False)
        assert "Demo" in call("/scan")
        html = call("/new?path=" + path)
        token = re.search('name="token" value="([^"]+)"', html)[1]
        data = dict(code="demo", name="TestOne", path=path, owner="Team",
                    tasks="detect，track", status="研发中", token=token)
        assert "重新打开" in call("/save", dict(data, token="bad"), 403)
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
        item = dict(line=2, directory="runs/demo", data=dict(run_id="abc", status="completed", model="test", task="detect", imgsz="640"),
                    files={"best": {"path": "runs/demo/weights/best.pt", "state": "可读"}},
                    metrics={}, parameters={}, figures={"labels.jpg": {"digest": "a" * 64}})
        source = dict(rows=[item, dict(line=3, error="列数异常")], sha256="test",
                      warnings=["索引第 7 行未能唯一匹配，请复核"])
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
        overview = call("/projects/1")
        assert "补充索引待核实 · 1" in overview and "索引第 7 行" in overview
        assert "正常完成</small><b>1</b>" in overview and "训练次数</small><b>1</b>" in overview
        assert "uid=abc&amp;revision=2" in overview and "uid=abc&amp;revision=1" not in overview
        assert "匹配 0 / 2 条" in call(url+"?pending=true")
        assert "runs/demo" in call(url+"?"+urlencode(dict(training="已完成",evaluation="待核实")))
        batches = url + "/batches/"
        assert batches + "1" in html and "查看本批次实验" in html
        call(batches+"1", login=False, status=401)
        call(batches+"999", status=404)
        original = call(batches+"1")
        assert "导入前 0 → 导入后 1" in original
        assert "导入前 1 → 导入后 1" in call(batches+"2")
        assert "runs/demo" in original and "uid=abc&amp;revision=1" in original and "revision=2" not in original
        assert "uid=abc&amp;revision=2" in call(batches+"2") and "<td>更新</td>" in call(batches+"2")
        assert batches+"1" in call("/projects/1/results?uid=abc&revision=1")
        call(url, update, 409)
        # A new scan must supersede the old snapshot, even if only one of two runs changed.
        (p / "updates").mkdir()
        key = hashlib.sha256(path.encode()).hexdigest()
        other = dict(item, directory="runs/other", line=4, data=dict(item["data"], run_id="other"),
                     files={"best": {"path": "runs/other/weights/best.pt", "state": "可读"}})
        source["rows"].append(other)
        other["data"]["status"] = "completed_training_not_yet_evaluated_on_independent_test"
        refresh()
        filtered = call(url+"?pending=true")
        assert "匹配 1 / 3 条" in filtered and "runs/other" in filtered and "runs/demo" not in filtered
        assert 'name="digest"' not in filtered and "runs/other" not in call("/projects/1")
        other["data"]["status"] = "completed"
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
            item["metrics"] = {"epochs.末轮": {"recall": 0.8123}, "逐轮": [{"epoch": 1, "loss": 0.4321}]}
            item["splits"] = {"训练集": "dataset/frozen/train"}
            html = rescan()
            assert "runs/demo" in call(batches+"4") and "runs/other" not in call(batches+"4")
            assert "批次 #4 已完成" in html and "更新 1" in html and "跳过 1" in html
            assert "未创建导入批次" in rescan()
            call("/projects/1/results?uid=abc&revision=3")
            call("/projects/1/results?uid=other&revision=2", status=404)
            models = "/projects/1/models"
            call("/models", login=False, status=401)
            assert "登记外部模型" in call("/models?project=1")
            assert "外部来源" in call(models + "/new")
            check = dict(token=token, uid="abc", revision=3, role="best")
            call(models+"/check", dict(check, role="../bad"), 409)
            call(models+"/check", dict(check, token="bad"), 403)
            call(models+"/check", dict(check, revision=1), 409)
            def measure(route, data, digest, status=200, directory="runs/demo"):
                request = pool.submit(call, route, data, status)
                with listener.accept()[0] as connection:
                    ref = hashlib.sha256((directory + "/weights/" + data.get("role", "best") + ".pt").encode()).hexdigest()
                    assert connection.makefile("rb").readline() == f"{key} {ref}\n".encode()
                    result = dict(status="已核验", sha256=digest, size=3, modified="2027-01-02T00:00:00+00:00")
                    connection.sendall(json.dumps(result).encode()+b"\n")
                return request.result()

            h, new = "a"*64, "b"*64
            source["contexts"] = {"runs/demo": dict(run_name="A&B", classes="0: head, 1: helmet")}
            refresh()
            page = measure(models+"/check", check, h)
            for name, value in dict(name="A&amp;B", task="detect", inputs="640", outputs="检测框、置信度、类别 ID",
                                    classes="0: head, 1: helmet").items():
                assert f'name="{name}" value="{value}"' in page
            assert 'name="name" value=""' in call(models + "/new")
            assert re.search(r'name="task"[^>]+readonly', page)
            assert ">保存模型版本</button>" in page
            assert "2027-01-02 08:00:00+08:00" in page
            snap_id = re.search('name="snapshot" value="([a-f0-9]+)"', page)[1]
            fields = dict(check, snapshot=snap_id, expected=h, name="test model", task="detect",
                          framework="YOLO", owner="team", note="initial")
            proc.terminate()
            proc.wait(timeout=10)
            proc, base = start()
            assert token in call(models + "/new")
            measure(models, fields, new, 409)
            card = measure(models, fields, h)
            assert "test model · V1" in card and h in card and "已核验" in card
            assert re.search(r"已登记 · \d{4}-\d\d-\d\d \d\d:\d\d:\d\d\+08:00", card)
            fields.update(model_id=1)
            measure(models, fields, h, 409)
            assert "文件已替换" in measure("/models/1/verify", dict(token=token), new)
            assert h in call("/models/1") and new in call("/models/1")
            call(models, dict(fields, expected=new), 409)
            preview_html = measure(models+"/check", check, new)
            proof = re.search('name="snapshot" value="([a-f0-9]+)"', preview_html)[1]
            page = measure(models, dict(fields, expected=new, parent=1, snapshot=proof), new)
            assert "test model · V2" in page and "test model · V1" in page
            assert '<small>父模型</small><a href="/models/1">' in page
            assert '<small>直接微调版本</small><div><a' in call("/models/1")
            linked_results = call("/projects/1/results?uid=abc&revision=3")
            assert "已登记模型" in linked_results and linked_results.count("test model ↗") == 2
            assert "<td>V1</td><td>best.pt</td><td>已登记</td>" in linked_results
            for other_page in ("/projects/1/results?uid=abc&line=5", "/projects/1/results?uid=abc&revision=2",
                               "/projects/1/results?uid=other&revision=1"):
                assert "已登记模型" not in call(other_page)
            assert page.count('/events"') == 1 and "更新生命周期" in page
            assert all(s not in page for s in ("添加评估记录", "添加转换产物", "添加配置引用",
                                               "关联评估记录", "关联转换产物", "关联部署信息"))
            assert "文件已替换" in call("/models/1")
            other_model = dict(token=token, name="external", task="detect", owner="team", note="test",
                               external="/outside/model.onnx", provenance="manifest", format="ONNX", framework="ORT")
            external = call(models, other_model)
            assert "待核实" in external and "重新核验" not in external
            call(models, dict(other_model, model_id=2), 409)
            assert "external" in call("/models?fmt=ONNX&framework=ORT&state=Registered&project=1")
            assert "test model" not in call("/models?fmt=ONNX")
            print("PASS: verified registration, stale file, duplicate, replacement, parent, external and filters")
            route = re.search(r'action="(/models/\d+/events)"', page)[1]
            event = dict(token=token, seq=0, evidence="test", kind="生命周期", state="Candidate")
            expired = dict(event, state="Evaluating", token="retired", evidence="draft & text")
            rejected = call(route, expired, 403)
            assert "重新打开" in rejected and "draft" not in rejected and token not in rejected
            retry = call(route, expired, 403, same_origin=True)
            assert 'value="Evaluating" selected' in retry and 'value="draft &amp; text"' in retry
            assert 'name="seq" value="0"' in retry and token in retry and "未保存" in retry
            print("PASS: restart preserves preview and token, expired forms rejected without writes")
            assert 'role="alert"' in call(route, event, 409)
            production = dict(event, state="Production")
            missing = call(route, production, 409)
            assert "请填写服务、目标范围、生产生效时间" in missing and '<details open>' in missing
            assert 'value="Production" selected' in missing and 'name="evidence" value="test"' in missing
            partial = dict(production, service="A&B", target="  ", effective="2026-01-01T00:00:00+08:00")
            error = call(route, partial, 409)
            assert "请填写目标范围" in error and 'name="service" value="A&amp;B"' in error
            assert 'name="effective" value="2026-01-01T00:00:00+08:00"' in error
            assert "时区" in call(route, dict(partial, target="cam", effective="2026-01-01T00:00"), 400)
            assert "不能晚于当前时间" in call(route, dict(partial, target="cam", effective="2099-01-01T00:00+08:00"), 400)
            assert "请填写证据" in call(route, dict(partial, evidence=" "), 400)
            assert "文件已替换" in call("/models/1/events", dict(partial, target="cam"), 409)
            report = dict(protocol="protocol", snapshot="snapshot", classes=["helmet"], scores={"new_scene_mAP50": .7},
                          path="report.json", sha256="a"*64, manifest="manifest.json")
            source["contexts"] = {"runs/demo": dict(best_hash=new, reports=[report]),
                                  "runs/other": dict(best_hash=h, reports=[dict(report, scores={"new_scene_mAP50": .6})])}
            refresh()
            card = call(route.removesuffix("/events"))
            assert "report.json" in call("/projects/1/results?uid=abc&revision=3")
            old_detail = call("/projects/1/results?uid=abc&revision=2")
            assert "report.json" not in old_detail and "最新目录快照" not in old_detail
            baseline = re.search('option value="([a-f0-9]{128})"', card)[1]
            promoted = measure(route, dict(event, baseline=baseline), new)
            assert "manifest.json" in promoted and "Candidate" in promoted
            config = dict(token=token, seq=1, evidence="service/config", kind="配置引用", service="det", target="camera")
            build = dict(token=token, seq=2, kind="转换产物", location="engine", source=h, engine="TensorRT INT8",
                         environment="test", build="batch 1", evidence="build record")
            evaluation = dict(token=token, seq=3, kind="评估记录", evidence="night-test")
            for entry in (config, dict(build, calibration="calibration data"), evaluation):
                call(route, dict(entry, seq=1), 400)
            # Historical evidence remains readable after the manual forms are retired.
            from src.projects import app as registry
            def training(name, weight):
                uid = "runs/"+name
                item = dict(directory=uid, data=dict(run_id=uid),
                            files=dict(best=dict(path=uid+"/weights/best.pt", state="可读")))
                return dict(item=item, revision=1, context=dict(initial_weight=weight))
            parent = training("one", "net.pt")
            child = training("two", "runs/one/weights/best.pt")
            grandchild = training("three", "runs/two/weights/best.pt")
            group = [grandchild, parent, child]
            v = dict(id=1, run_id="runs/one", revision=1, verification="已核验", path="runs/one/weights/best.pt")
            roots, nodes = registry.models.training_tree(group, [v])
            assert roots[0]["children"][0]["children"][0]["children"][0]["run"] == grandchild
            assert nodes["runs/two"]["suggested"] == v
            child["context"]["resumed"] = True
            assert registry.models.training_tree(group, [v])[1]["runs/two"]["label"] == "续训 · best.pt"
            child["context"].pop("resumed")
            for candidates in ([], [v,dict(v,id=2)], [dict(v,revision=2)], [dict(v,verification="文件已替换")]):
                assert not registry.models.auto_parent(child, group, candidates)
            for value in ("best.pt", "/other/runs/one/weights/best.pt", "runs/two/weights/last.pt"):
                test = training("two", value)
                assert not registry.models.auto_parent(test, [parent, test], [v])
            parent["context"]["initial_weight"] = "runs/two/weights/best.pt"
            roots, nodes = registry.models.training_tree(group, [v])
            assert len(roots) == 2 and all(r["label"] == "循环引用" for r in roots)
            assert "suggested" not in nodes["runs/two"]
            print("PASS: training tree, ambiguous versions, self, foreign path, cycles")
            assert registry.hk_time("2027-01-02 03:48:04.452958+00:00") == "2027-01-02 11:48:04+08:00"
            assert registry.hk_time("2027-01-01T17:00:00Z", date_only=True) == "2027-01-02"
            assert registry.hk_time("2027-01-02T11:48:04+08:00") == "2027-01-02 11:48:04+08:00"
            from fastapi import HTTPException
            with registry.connect() as db:
                assert db.execute("SELECT current_schema() AS s").fetchone()["s"] == "p0_test"
                def record(data):
                    version = registry.models.version(db, int(route.split("/")[2]))
                    return registry.models.append(db, version, registry.models.Entry(**data), {}, None)
                assert record(config)
                try:
                    record(build)
                except HTTPException as exc:
                    assert exc.status_code == 400
                else:
                    raise AssertionError("missing calibration")
                assert record(dict(build, calibration="calibration data")) and record(evaluation)
            linked = call(route.removesuffix("/events"))
            for value in ("关联评估记录", "night-test", "关联转换产物", "build record", "关联部署信息",
                          "生效状态", "待核实", "service/config"):
                assert value in linked
            assert "night-test" not in call("/models/1")
            deployed = dict(event, seq=4, state="Production", service="det", target="camera",
                            effective="2026-01-01T00:00:00+00:00")
            assert "2026-01-01 08:00:00+08:00" in measure(route, deployed, new)
            assert "camera2" in measure(route, dict(deployed, seq=5, target="camera2"), new)
            overview = call("/projects/1")
            assert "配置引用 · 待核实" in overview and "service/config" in overview
            assert overview.count("生产使用记录") == 2 and "camera2" in overview
            assert "2026-01-01 08:00:00+08:00" in overview
            print("PASS: project counts, filtered history, imported-only evidence, deployment records")
            stale = call(route, dict(deployed, seq=5), 409)
            assert 'name="seq" value="5"' in stale and "刷新模型卡" in stale and "保存生命周期" not in stale
            mismatch = measure(route, dict(deployed, seq=6, target="camera3"), h, 409)
            assert 'role="alert"' in mismatch and 'name="target" value="camera3"' in mismatch
            assert "文件已替换" in call(route.removesuffix("/events"))
            print("PASS: lifecycle evidence, stale writes, deployment reference and conversion evidence")
            source["contexts"] = {"runs/demo": {"best_hash": h, "best_reports": {"test.weights": new}}}
            refresh()
            conflict = measure(models+"/check", check, new)
            assert "摘要冲突" in conflict and h in conflict and new in conflict
            proof = re.search('name="snapshot" value="([a-f0-9]+)"', conflict)[1]
            flagged = measure(models, dict(fields, snapshot=proof, model_id=0, name="conflict", expected=new), new)
            assert "摘要冲突" in flagged
            source.pop("contexts")
            refresh()
            print("PASS: conflicting reported and measured checksums remain visible")
            pick = url + "?register=true"
            assert pick in call("/models") and pick in call("/models?project=1")
            assert "确认导入" not in call(pick) and ">登记模型</button>" in call(pick)
            history_page = call(url)
            assert "Results ↗" in history_page and "/models/check" not in history_page
            old_rows = source["rows"]
            def pending(name, line):
                return dict(item, directory=name, line=line, data=dict(item["data"], run_id=name),
                            files={"best": {"path": name+"/weights/best.pt", "state": "可读"}})
            source["rows"] = [pending("runs/fresh", 6), pending("runs/later", 7)]
            source["rows"][0]["files"] = {"best": {"path": "runs/fresh/weights/best.pt", "state": "不存在"},
                                         "last": {"path": "runs/fresh/weights/last.pt", "state": "可读"}}
            refresh()
            assert call(pick).count(">登记模型</button>") == 2
            assert 'value="last" selected>last.pt' in call(pick) and 'value="best" disabled' in call(pick)
            assert "确认导入 2 条实验记录" in call(url)
            fresh = dict(check, uid="runs/fresh", revision=0, role="last")
            preview_html = measure(models+"/check", fresh, h, directory="runs/fresh")
            assert 'name="name" value="fresh"' in preview_html and 'name="classes" value=""' in preview_html
            assert "/models/check" not in call(url)
            assert "导入本条实验并保存模型版本" in preview_html
            proof = re.search('name="snapshot" value="([a-f0-9]+)"', preview_html)[1]
            save = dict(fields, **fresh, snapshot=proof)
            measure(models, dict(save, model_id=999), h, 409, directory="runs/fresh")
            assert "确认导入 2 条实验记录" in call(url)
            card = measure(models, save, h, directory="runs/fresh")
            assert "runs/fresh · 修订 1" in card and "确认导入 1 条实验记录" in call(url)
            assert '<small>其他同系列版本</small><div><a' in card
            assert "<td>last.pt</td>" in call("/projects/1/results?uid=runs/fresh&revision=1")
            call(models, save, 409)
            call("/projects/1/results?uid=runs/later&revision=1", status=404)
            source["rows"] = old_rows
            refresh()
            print("PASS: direct registration, selected experiment only, failed save rollback and replay")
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
        hidden = call(batches+"1")
        assert "runs/demo" not in hidden and "1 条实验已隐藏" in hidden
        print("PASS: batch links, original revision, changed rows only, auth and hidden runs")
        assert "实验目录 0 个" in call(url)
        call("/projects/1/results?uid=abc&revision=1", status=404)
        call("/projects/1/results?uid=abc&revision=3", status=404)
        frozen = call("/models/1")
        old_baseline = call(route.removesuffix("/events"))
        assert "基线 · other · 修订 1 · 来源不可用" in old_baseline and "uid=other" not in old_baseline
        assert "最新扫描 · 来源不可用" in frozen and 'class="snapshot" open' in frozen
        assert "uid=abc" not in frozen and "runs/demo/weights/best.pt" in frozen
        assert all(x in frozen for x in ("abc · 修订 3", "dataset/frozen/train", "0.8123", "0.4321", "640", h))
        print("PASS: revision-specific models, separate relationships, missing-source snapshot")
        print("PASS: import authorization, stale preview, revisions, duplicate, error and conflict")
        print("PASS: registry, archive, confirmation, auth, stale requests, missing path rollback, return and re-register")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
