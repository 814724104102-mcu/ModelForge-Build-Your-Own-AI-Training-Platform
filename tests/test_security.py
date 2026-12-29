import io
import secrets
import subprocess
from zipfile import ZipFile

import pytest
from fastapi import HTTPException

from backend import ingestion
from tests.test_api import client, register  # noqa: F401


def test_quotas_and_isolation(client, monkeypatch):  # noqa: F811
    for name in ["WORKSPACE_PROJECTS", "WORKSPACE_VERSIONS", "WORKSPACE_API_KEYS"]:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("WORKSPACE_DATA_BYTES", "4")
    for email in ["one@example.org", "two@example.org"]:
        register(client, email)
        body = {"name": "Test"}
        pid = client.post("/api/projects", json=body).json()
        assert client.post("/api/projects", json=body).status_code == 409
        assert client.post("/api/keys", json=body).is_success
        assert client.post("/api/keys", json=body).status_code == 409
        path = f"/api/projects/{pid}/files"
        assert (
            client.post(path, files={"file": ("x.csv", b"x\n123")}).status_code == 409
        )
        files = {"file": ("x.csv", b"x\n1")}
        version = client.post(path, files=files).json()
        assert client.post(path, files=files).status_code == 409
        assert client.post(f"/api/files/{version}/delete").is_success
        assert client.post(path, files=files).is_success


def test_security_headers(client):  # noqa: F811
    assert (
        client.post("/api/logout", headers={"sec-fetch-site": "cross-site"}).status_code
        == 403
    )
    response = client.get("/api/home")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_parser_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        assert "DATABASE_URL" not in kwargs["env"]
        raise subprocess.TimeoutExpired(args[0], 20)

    monkeypatch.setenv("DATABASE_URL", secrets.token_hex())
    monkeypatch.setattr(ingestion.subprocess, "run", timeout)
    with pytest.raises(HTTPException) as err:
        ingestion.load_frame(b"a\n1", ".csv")
    assert err.value.status_code == 422


def test_float_precision():
    frame = ingestion.load_frame(b"value\n1.234567890123456e-13\n", ".csv")
    assert frame.iloc[0, 0] == pytest.approx(1.234567890123456e-13, rel=1e-14, abs=0)


def test_malformed():
    archive = io.BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("xl/workbook.xml", "<!DOCTYPE x>")
    for suffix, data in [
        (".csv", b"x,x\n1,2"),
        (".json", b'[{"x":{"a":1}}]'),
        (".parquet", b"invalid"),
        (".xlsx", archive.getvalue()),
    ]:
        with pytest.raises(HTTPException) as err:
            ingestion.load_frame(data, suffix)
        assert err.value.status_code == 422
