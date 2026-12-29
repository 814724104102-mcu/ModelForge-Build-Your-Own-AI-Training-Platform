from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend import metrics
from backend.database import Base, Inference, Run


def test_private_metrics(tmp_path, monkeypatch):
    eng = create_engine("sqlite:///" + str(tmp_path / "monitor.db"))
    Base.metadata.create_all(eng)
    monkeypatch.setattr(metrics, "engine", eng)
    with Session(eng) as s:
        from uuid import uuid4

        r = Run(
            workspace=str(uuid4()),
            version=str(uuid4()),
            config={},
            status="complete",
            token="hidden",
        )
        s.add(r)
        s.flush()
        for public in (True, False):
            s.add(Inference(run=r.id, public=public, count=7, failed=False, latency=12))
        s.commit()
    text = TestClient(metrics.app).get("/metrics").text
    assert "forge_active_models 1\n" in text and "forge_prediction_rows 7\n" in text
    assert "hidden" not in text
