import io
import secrets

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from backend import main
from backend.database import Base


@pytest.fixture
def client(tmp_path, monkeypatch):
    engine = create_engine("sqlite:///" + str(tmp_path / "test.db"))
    Base.metadata.create_all(engine)
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "root", tmp_path)
    monkeypatch.setattr(main, "supabase", None)
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)
    return TestClient(main.app, client=(secrets.token_hex(8), 1234))


def test_recovery_and_delete(client, tmp_path):
    c = client
    data = register(c, "recover@example.org")
    pid = c.post("/api/projects", json={"name": "test"}).json()
    c.post(f"/api/projects/{pid}/files", files={"file": ("a.csv", b"x\n1")})
    assert (
        c.post(
            "/api/account/delete", json={"password": secrets.token_hex(12)}
        ).status_code
        == 401
    )
    code = c.post("/api/account/recovery", json=data).json()["token"]
    new = {**data, "password": secrets.token_hex(16), "code": code}
    assert c.post("/api/auth-local/reset", json=new).is_success
    assert c.get("/api/home").status_code == 401
    assert c.post("/api/auth-local/reset", json=new).status_code == 401
    assert c.post("/api/auth/login", json=data).status_code == 401
    assert c.post("/api/auth/login", json=new).is_success
    assert c.post("/api/account/delete", json=new).is_success
    assert c.post("/api/auth/login", json=new).status_code == 401
    assert not [p for p in tmp_path.iterdir() if p.suffix != ".db"]


def register(c, email):
    data = {"email": email, "password": secrets.token_hex(12)}
    assert c.post("/api/auth/register", json=data).is_success
    return data


def test_request_limits(client):
    assert client.post("/api/projects", content=b"x" * 16385).status_code == 413
    assert (
        client.post(
            "/api/projects/invalid/files", content=b"x" * (11 * 1024**2 + 1)
        ).status_code
        == 413
    )
    with TestClient(main.app, client=("192.0.2.5", 1234)) as other:
        for _ in range(20):
            assert other.post("/api/auth/login", json={}).status_code == 422
        assert other.post("/api/auth/login", json={}).status_code == 429


def test_key_scope(client):
    c = client
    owner = register(c, "owner@example.org")
    c.post("/api/projects", json={"name": "private"})
    c.post("/api/profile", json={"name": "Taylor"})
    token = c.post("/api/keys", json={"name": "reader"}).json()["token"]
    headers = {"X-API-Key": token}
    home = c.get("/api/home").json()
    assert home["profile"] == "Taylor" and token not in str(home)
    assert len(home["activity"]) == 3
    path = "/api/keys/" + home["keys"][0]["id"] + "/revoke"
    c.post("/api/logout")
    assert c.get("/api/home", headers=headers).status_code == 401
    assert c.get("/api/v1/projects", headers=headers).json() == home["projects"]
    register(c, "second@example.org")
    assert not c.get("/api/home").json()["keys"]
    assert c.post(path).status_code == 404
    c.post("/api/auth/login", json=owner)
    assert c.post(path).is_success
    assert c.get("/api/v1/projects", headers=headers).status_code == 401


def test_isolation(client):
    c = client
    assert c.get("/api/home").status_code == 401
    data = register(c, "a@example.org")
    pid = c.post("/api/projects", json={"name": "First"}).json()
    path = f"/api/projects/{pid}/files"
    assert c.post(path, files={"file": ("bad.xlsx", b"bad")}).status_code == 422
    files = {"file": ("x.csv", b"x,y\n1,2")}
    vid = c.post(path, files=files).json()
    url = "/api/files/" + vid
    assert c.get(url).content == files["file"][1]
    c.post(path, files=files)
    assert len(c.get("/api/home").json()["files"]) == 2
    c.post("/api/logout")
    assert c.get(url).status_code == 401
    register(c, "b@example.org")
    assert c.get(url).status_code == 404
    assert c.post(path, files=files).status_code == 404
    assert c.get("/api/home").json()["projects"] == []
    assert c.post("/api/auth/login", json=data).is_success
    assert c.get(url).is_success


@pytest.mark.parametrize("fmt", ["xlsx", "json", "parquet", "csv"])
def test_ingest(client, fmt):
    register(client, "user@example.org")
    pid = client.post("/api/projects", json={"name": "First"}).json()
    b = io.BytesIO()
    df = pd.DataFrame({"x": [1, None], "y": ["a", "b"]})
    if fmt == "json":
        b.write(df.to_json(orient="records").encode())
    else:
        getattr(df, "to_" + ("excel" if fmt == "xlsx" else fmt))(b, index=False)
    assert client.post(
        f"/api/projects/{pid}/files", files={"file": ("x." + fmt, b.getvalue())}
    ).is_success
    assert client.get("/api/home").json()["files"][0]["rows"] == 2
