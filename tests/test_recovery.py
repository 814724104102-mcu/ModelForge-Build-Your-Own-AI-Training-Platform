from datetime import timedelta

from sqlalchemy.orm import Session

from backend import jobs, main
from backend.database import Run, Version
from tests.test_api import client, register  # noqa: F401


def test_lost_jobs(client, monkeypatch):  # noqa: F811
    register(client, "lost@example.org")
    p = client.post("/api/projects", json={"name": "Lease"}).json()
    v = client.post(
        f"/api/projects/{p}/files", files={"file": ("x.csv", b"x\n1")}
    ).json()
    sent = []
    monkeypatch.setattr(jobs, "dispatch", sent.append)
    with Session(main.engine) as s:
        w = s.get(Version, v)
        from backend.database import Dataset, Project

        project = s.get(Project, s.get(Dataset, w.dataset).project)
        for status, attempt, minutes in [
            ("running", 1, 18),
            ("running", 2, 18),
            ("running", 1, 1),
            ("queued", 0, 4),
            ("cancelled", 1, 99),
        ]:
            s.add(
                Run(
                    config={},
                    workspace=project.workspace,
                    version=v,
                    status=status,
                    attempt=attempt,
                    heartbeat=jobs.now() - timedelta(minutes=minutes),
                )
            )
        s.commit()
        assert jobs.reconcile.run() == 2
        assert jobs.reconcile.run() == 0
        assert len(set(sent)) == 2
        assert s.query(Run).filter_by(status="failed").count() == 1
        assert s.query(Run).filter_by(status="running").count() == 1
        assert s.query(Run).filter_by(status="cancelled").count() == 1
