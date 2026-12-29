import secrets

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend import main
from backend.database import Base, Run, Version, Workspace


@pytest.fixture
def studio(tmp_path, monkeypatch):
    engine = create_engine("sqlite:///" + str(tmp_path / "studio.db"))
    Base.metadata.create_all(engine)
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "root", tmp_path)
    monkeypatch.setattr(main, "supabase", None)
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)
    client = TestClient(main.app, client=(secrets.token_hex(8), 1234))
    register(client, "first")
    pid = client.post("/api/projects", json={"name": "Lab"}).json()
    return client, f"/api/projects/{pid}"


def register(c, who):
    assert c.post(
        "/api/auth/register",
        json={"email": who + "@example.org", "password": secrets.token_hex(14)},
    ).is_success


@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("iris", "species"),
        ("wine", "cultivar"),
        ("churn", "churn"),
        ("students", "score"),
        ("housing", "price"),
    ],
)
def test_samples(studio, name, target):
    c, project = studio
    vid = c.post(project + "/samples/" + name).json()
    p = c.get(f"/api/files/{vid}/profile").json()
    assert p["fields"][-1]["name"] == target
    assert len(p["rows"]) == 10
    assert len(p["hist"]) > 1
    assert (
        p["quality"]["score"] == 100
        or name not in ("iris", "wine")
        or p["quality"]["duplicates"] > 0
    )


@pytest.mark.parametrize(
    "method", ["kmeans", "hierarchical", "gmm", "dbscan", "isolation"]
)
def test_segments(studio, method):
    c, project = studio
    vid = c.post(project + "/samples/iris").json()
    url = f"/api/files/{vid}/analysis"
    options = {
        "method": method,
        "features": ["petal length (cm)", "petal width (cm)"],
        "epsilon": 0.3,
    }
    result = c.post(url, json=options).json()
    assert len(result["rows"]) == 150
    if method == "isolation":
        assert 0 < result["metrics"]["flagged"] < 150
        assert result["rows"][0][1] >= result["rows"][-1][1]
    else:
        assert result["metrics"]["clusters"] >= 2
        assert -1 <= result["metrics"]["Silhouette"] <= 1
        assert result["metrics"]["Davies–Bouldin"] >= 0
        assert result["metrics"]["Calinski–Harabasz"] >= 0
    register(c, "second")
    assert c.post(url, json=options).status_code == 404


def test_forecast(studio):
    c, project = studio
    vid = c.post(project + "/samples/demand").json()
    url = f"/api/files/{vid}/analysis"
    options = {"method": "forecast", "date": "date", "target": "orders", "horizon": 10}
    result = c.post(url, json=options).json()
    assert result["metrics"]["training rows"] == 400
    assert result["metrics"]["holdout rows"] == 100
    assert result["metrics"]["holdout MAE"] < result["metrics"]["last-value MAE"]
    assert len(result["rows"]) == 10
    assert result["rows"][0][0].startswith("2024-05-15")
    assert c.post(url, json={**options, "date": "orders"}).status_code == 422


def test_delete(studio):
    c, project = studio
    old = c.post(project + "/samples/churn").json()
    new = c.post(project + "/samples/churn").json()
    with Session(main.engine) as s:
        s.add(Run(workspace=s.query(Workspace).one().id, version=old, config={}))
        key = s.get(Version, new).key
        s.commit()
    assert c.post(f"/api/files/{old}/delete").status_code == 409
    assert c.get(f"/api/files/{old}").is_success
    assert c.post(f"/api/files/{new}/delete").is_success
    assert not (main.root / key).exists()
    assert c.get(f"/api/files/{new}").status_code == 404
    register(c, "third")
    assert c.post(f"/api/files/{old}/delete").status_code == 404


def test_transform(studio):
    c, project = studio
    original = b"x,y,z\n1,2,red\n1,2,red\n3,4,blue\n5,6,\n"
    vid = c.post(project + "/files", files={"file": ("d.csv", original)}).json()
    base = f"/api/files/{vid}"
    p = c.get(base + "/profile?column=x&other=y&q=blue").json()
    assert p["quality"] == {
        "score": 88.3,
        "missing": 1,
        "constant": 0,
        "duplicates": 1,
        "rows": 4,
        "width": 3,
    }
    assert p["matches"] == 1 and p["rows"] == [[3, 4, "blue"]]
    assert p["pairs"][-1] == [5, 6]
    op = {"column": "x", "other": "y", "op": "product"}
    preview = c.post(base + "/transform", json=op).json()
    assert preview["rows"][-1][-1] == 30
    assert len(c.get("/api/home").json()["files"]) == 1
    result = c.post(
        base + "/transform", json={"column": "x", "op": "deduplicate", "commit": True}
    ).json()
    assert result["after"]["rows"] == 3
    assert c.get(base).content == original
    assert len(c.get("/api/home").json()["files"]) == 2
    register(c, "another")
    assert c.get(base + "/profile").status_code == 404
    assert c.post(base + "/transform", json=op).status_code == 404
    assert c.post(project + "/samples/iris").status_code == 404
