"""Private aggregate Prometheus exporter, never mounted on the public API."""

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from sqlalchemy import func
from sqlalchemy.orm import Session

from .database import Inference, Run, engine

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/metrics", response_class=PlainTextResponse)
def scrape():
    with Session(engine) as s:
        jobs = s.query(Run)
        calls = s.query(Inference).filter_by(public=True)
        rows, ms = (
            s.query(func.sum(Inference.count), func.avg(Inference.latency))
            .filter_by(public=True, failed=False)
            .one()
        )
        values = {
            "running_jobs": jobs.filter_by(status="running").count(),
            "completed_runs": jobs.filter_by(status="complete").count(),
            "active_models": jobs.filter(Run.token.is_not(None)).count(),
            "failed_requests": calls.filter_by(failed=True).count(),
            "prediction_rows": rows or 0,
            "mean_latency_ms": ms or 0,
        }
    return "".join(
        f"# TYPE forge_{key} gauge\nforge_{key} {value}\n"
        for key, value in values.items()
    )
