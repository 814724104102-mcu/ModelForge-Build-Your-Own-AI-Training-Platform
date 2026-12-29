import pytest

from backend import jobs
from tests.test_api import client, register  # noqa: F401


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_holdout(client, monkeypatch, task):  # noqa: F811
    c = client
    register(c, "fair@example.org")
    pid = c.post("/api/projects", json={"name": "Audit"}).json()
    rows = ["x,segment,y"]
    for i in range(250):
        label = i % 2 if task == "classification" else 3 * i + 7
        rows.append(f"{i},{i % 3},{label}")
    rows.append("251,,")
    v = c.post(
        f"/api/projects/{pid}/files",
        files={"file": ("audit.csv", "\n".join(rows).encode())},
    ).json()
    monkeypatch.setattr(jobs, "dispatch", jobs.execute.run)
    rid = c.post(
        "/api/runs",
        json={
            "version": v,
            "target": "y",
            "task": task,
            "exclude": ["segment"],
            "algorithms": ["linear"],
            "trials": 1,
        },
    ).json()
    path = f"/api/runs/{rid}/fairness"
    assert c.get(path).json()["columns"] == ["x", "segment"]
    assert c.get(path + "?column=y").status_code == 422
    assert c.get(path + "?column=x").status_code == 422
    audit = c.get(path + "?column=segment").json()
    assert audit["warnings"] and not audit["included"]
    groups = audit["groups"]
    assert len(groups) == 3
    assert sum(row["n"] for row in groups) == 50
    metric = "accuracy" if task == "classification" else "mae"
    overall = c.get("/api/runs").json()[0]["report"]["test"][metric]
    assert sum(row["n"] * row[metric] for row in groups) / 50 == pytest.approx(overall)
    if task == "classification":
        assert c.get(path + "?column=segment&positive=0").json()["positive"] == "0"
    register(c, "other@example.org")
    assert c.get(path + "?column=segment").status_code == 404
