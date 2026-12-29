import io
import json
import subprocess
import sys
import zipfile

from backend import jobs
from tests.test_api import client, register  # noqa: F401


def test_pipeline(client, monkeypatch, tmp_path):  # noqa: F811
    c = client
    owner = register(c, "ml@example.org")
    pid = c.post("/api/projects", json={"name": "Flowers"}).json()
    version = c.post(f"/api/projects/{pid}/samples/iris").json()
    config = {"version": version, "target": "species", "mode": "quick", "trials": 1}
    monkeypatch.setattr(jobs, "dispatch", lambda rid: None)
    rid = c.post("/api/runs", json=config).json()
    assert c.post(f"/api/runs/{rid}/cancel").is_success
    jobs.execute.run(rid)
    assert c.get("/api/runs").json()[0]["status"] == "cancelled"
    monkeypatch.setattr(jobs, "dispatch", jobs.execute.run)
    rid = c.post("/api/runs", json=config).json()
    run = next(r for r in c.get("/api/runs").json() if r["id"] == rid)
    assert run["status"] == "complete", run
    path = f"/api/runs/{rid}"
    data = {
        "records": [{col["name"]: col["example"] for col in run["report"]["schema"]}]
    }
    pred = c.post(path + "/predict", json=data)
    assert pred.is_success, pred.text
    key = c.post(path + "/deploy", json={"active": True}).json()["token"]
    headers = {"X-API-Key": key}
    url = f"/api/v1/models/{rid}"
    assert c.post(url + "/predict", json=data).status_code == 401
    assert (
        c.post(url + "/batch-predict", headers=headers, json=data).json() == pred.json()
    )
    assert c.get(url + "/health", headers=headers).is_success
    assert c.get(path + "/drift").json()["count"] == 1
    insights = c.get(path + "/insights").json()
    assert 0 <= insights["score"] <= 100 and len(insights["components"]) >= 5
    assert c.get(url + "/metadata", headers=headers).is_success
    assert (
        c.post(url + "/predict", headers=headers, json={"records": [{}]}).status_code
        == 422
    )
    assert len(c.get(path + "/history").json()) == 3
    register(c, "stranger@example.org")
    assert c.get("/api/runs").json() == []
    assert c.post(path + "/predict", json=data).status_code == 404
    c.post("/api/auth/login", json=owner)
    c.post(path + "/deploy", json={"active": False})
    assert c.get(url + "/health", headers=headers).status_code == 401
    assert c.get(path + "/pdf").content.startswith(b"%PDF")
    assert (
        run["report"]["winner"]
        in c.post(path + "/ask", json={"question": "which algorithm?"}).json()["answer"]
    )
    with zipfile.ZipFile(io.BytesIO(c.get(path + "/bundle").content)) as z:
        z.extractall(tmp_path)
    output = subprocess.check_output(
        [sys.executable, "predict.py"],
        cwd=tmp_path,
        input=json.dumps(data["records"]).encode(),
    )
    assert json.loads(output) == pred.json()
