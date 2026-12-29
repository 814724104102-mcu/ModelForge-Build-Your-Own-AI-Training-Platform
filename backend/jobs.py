import hashlib
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO

import joblib
import psutil
from celery import Celery
from sqlalchemy import func
from sqlalchemy.orm import Session

from .database import Activity, Dataset, Run, Version

broker = os.getenv("REDIS_URL")
celery = Celery("forge", broker=broker)
celery.conf.update(
    task_ignore_result=True,
    worker_prefetch_multiplier=1,
    task_soft_time_limit=900,
    task_time_limit=930,
    beat_schedule={"reconcile": {"task": "backend.jobs.reconcile", "schedule": 60.0}},
)
pool = ThreadPoolExecutor(max_workers=1)


def dispatch(rid):
    if broker:
        execute.delay(rid)
    else:
        pool.submit(execute.run, rid)


def now():
    return datetime.now(UTC).replace(tzinfo=None)


@celery.task
def reconcile():
    """Recover unclaimed messages and abandoned jobs beyond the worker hard limit."""
    from . import main

    with Session(main.engine) as s:
        current = now()
        stale = s.query(Run).filter(
            Run.status == "running",
            func.coalesce(Run.heartbeat, Run.created) < current - timedelta(minutes=17),
        )
        stale.filter(Run.attempt >= 2).update(
            {"status": "failed", "error": "Worker lease expired twice"},
            synchronize_session=False,
        )
        stale.filter(Run.attempt < 2).update(
            {"status": "queued"}, synchronize_session=False
        )
        ready = (
            s.query(Run)
            .filter(
                Run.status == "queued",
                func.coalesce(Run.heartbeat, Run.created)
                < current - timedelta(minutes=3),
            )
            .with_for_update(skip_locked=True)
            .limit(100)
            .all()
        )
        pending = [r.id for r in ready]
        for row in ready:
            row.heartbeat = current
        s.commit()
    for rid in pending:
        dispatch(rid)
    return len(pending)


@celery.task
def execute(rid):
    from . import main

    with Session(main.engine) as s:
        q = s.query(Run).filter_by(id=rid)
        if not q.filter_by(status="queued").update(
            {"status": "running", "attempt": Run.attempt + 1, "heartbeat": now()}
        ):
            return
        attempt = q.one().attempt
        q = q.filter_by(attempt=attempt)
        s.commit()
        start = time.monotonic()
        process = psutil.Process()
        process.cpu_percent()

        def progress(info):
            elapsed = time.monotonic() - start
            if elapsed > 900:
                raise TimeoutError()
            info = dict(
                info,
                elapsed=elapsed,
                memory=process.memory_info().rss,
                cpu=process.cpu_percent(),
            )
            if not q.filter_by(status="running").update(
                {"progress": info, "heartbeat": now()}
            ):
                raise InterruptedError()
            s.commit()

        try:
            from ml_engine.engine import train

            from .studio import load_frame

            run = q.one()
            version = s.get(Version, run.version)
            name = s.get(Dataset, version.dataset).name
            cfg = run.config
            key = version.key
            workspace = run.workspace
            s.commit()
            df = load_frame(key, name)
            model, report = train(df, cfg["target"], cfg, progress)
            if not q.filter_by(status="running").first():
                return
            s.commit()
            if os.getenv("MLFLOW_TRACKING_URI"):
                from .tracking import track

                try:
                    report["tracking"] = track(rid, cfg, report, model)
                except Exception as exc:  # noqa: BLE001
                    report["tracking"] = {"error": type(exc).__name__}
            buf = BytesIO()
            joblib.dump(model, buf, compress=3)
            data = buf.getvalue()
            artifact = secrets.token_hex(24)
            if not q.filter_by(status="running").update(
                {
                    "artifact": artifact,
                    "checksum": hashlib.sha256(data).hexdigest(),
                    "status": "complete",
                    "report": report,
                }
            ):
                return
            main.save(artifact, data)
            s.add(Activity(workspace=workspace, action="Trained " + report["winner"]))
            s.commit()
        except Exception as exc:  # noqa: BLE001
            s.rollback()
            reason = (
                str(exc)[:250] if isinstance(exc, ValueError) else type(exc).__name__
            )
            q.filter_by(status="running").update({"status": "failed", "error": reason})
            s.commit()
