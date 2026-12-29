import hashlib
import json
import os
import secrets
import time
from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import Literal
from uuid import UUID

import httpx
import joblib
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import jobs, main
from .database import (
    Activity,
    Dataset,
    Inference,
    Project,
    Release,
    Run,
    Version,
    Workspace,
)

router = APIRouter(prefix="/api")


class Config(BaseModel):
    version: UUID
    target: str
    task: Literal["auto", "classification", "regression"] = "auto"
    mode: Literal["quick", "balanced", "advanced"] = "quick"
    seed: int = Field(default=42, ge=0, le=2147483647)
    trials: int = Field(default=5, ge=0, le=50)
    exclude: list[str] = []
    impute: Literal["mean", "median", "most_frequent", "knn", "constant"] = "median"
    scale: Literal["standard", "minmax", "robust", "none"] = "standard"
    balance: bool = False
    encoding: Literal["onehot", "ordinal"] = "onehot"
    selection:Literal["none","pca","mutual","rfe","trees"]="none"
    metric: Literal["accuracy", "f1", "balanced_accuracy", "r2", "neg_mae"] | None = (
        None
    )
    algorithms: (
        list[
            Literal[
                "linear",
                "tree",
                "forest",
                "knn",
                "boost",
                "svm",
                "voting",
                "stacking",
                "weighted",
                "extra_trees",
                "mlp",
                "naive_bayes",
                "lasso",
                "elastic",
                "ols",
                "catboost",
                "xgboost",
                "lightgbm",
                "torch",
            ]
        ]
        | None
    ) = None
    search: Literal["tpe", "random", "grid"] = "tpe"


class Deployment(BaseModel):
    active: bool


class Inputs(BaseModel):
    records: list[dict[str, str | int | float | bool | None]] = Field(
        min_length=1, max_length=1000
    )


def owned(rid: UUID, w=Depends(main.workspace), s: Session = Depends(main.db)):
    r = s.query(Run).filter_by(workspace=w, id=str(rid)).first()
    if not r:
        raise HTTPException(404)
    return r


def ready(r=Depends(owned)):
    if r.status != "complete":
        raise HTTPException(409, "Model unavailable")
    return r


@router.post("/runs")
def launch(data: Config, w=Depends(main.workspace), s: Session = Depends(main.db)):
    s.query(Workspace).filter_by(id=w).with_for_update().one()
    v = (
        s.query(Version)
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w, Version.id == str(data.version))
        .first()
    )
    if not v:
        raise HTTPException(404)
    if data.target not in v.columns or data.target in data.exclude:
        raise HTTPException(422, "Invalid target")
    if (
        s.query(Run)
        .filter(Run.workspace == w, Run.status.in_(["queued", "running"]))
        .count()
        >= 3
    ):
        raise HTTPException(429, "Three active runs per workspace")
    r = Run(
        workspace=w,
        version=v.id,
        config=data.model_dump(mode="json", exclude_none=True),
    )
    s.add(r)
    s.commit()
    try:
        jobs.dispatch(r.id)
    except Exception:  # noqa: BLE001
        r.status = "failed"
        r.error = "Worker queue unavailable"
        s.commit()
        raise HTTPException(503, r.error)
    return r.id


def summary(r, s):
    count, latency = (
        s.query(func.sum(Inference.count), func.avg(Inference.latency))
        .filter_by(run=r.id, failed=False)
        .one()
    )
    return {
        "id": r.id,
        "version": r.version,
        "config": r.config,
        "target": r.config["target"],
        "status": r.status,
        "created": r.created,
        "progress": r.progress,
        "error": r.error,
        "active": bool(r.token),
        "count": count or 0,
        "latency": latency or 0,
        "report": r.report,
    }


@router.get("/runs")
def runs(w=Depends(main.workspace), s: Session = Depends(main.db)):
    return [
        summary(r, s)
        for r in s.query(Run).filter_by(workspace=w).order_by(Run.created.desc())
    ]


@router.get("/runs/{rid}/events")
def stream(r=Depends(owned)):
    import asyncio

    rid = r.id

    async def events():
        while True:
            with Session(main.engine) as session:
                row = session.get(Run, rid)
                if not row:
                    return
                status = row.status
                payload = json.dumps({"status": status, "progress": row.progress})
            yield "data: " + payload + "\n\n"
            if status not in ("running", "queued"):
                return
            await asyncio.sleep(1)

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/runs/{rid}/cancel")
def cancel(r=Depends(owned), s: Session = Depends(main.db)):
    if (
        not s.query(Run)
        .filter(Run.id == r.id, Run.status.in_(["running", "queued"]))
        .update({"status": "cancelled"})
    ):
        raise HTTPException(409)
    s.commit()
    return True


@router.post("/runs/{rid}/deploy")
def deploy(data: Deployment, r=Depends(ready), s: Session = Depends(main.db)):
    key = "deploy_" + secrets.token_urlsafe(32) if data.active else None
    r.token = main.digest(key) if key else None
    s.add(
        Activity(
            workspace=r.workspace, action=("Activated " if key else "Disabled ") + r.id
        )
    )
    s.commit()
    return {"token": key}


def deployed(
    rid: UUID, x_api_key: str = Header(default=""), s: Session = Depends(main.db)
):
    r = (
        s.query(Run)
        .filter_by(id=str(rid), token=main.digest(x_api_key), status="complete")
        .first()
    )
    if not r:
        raise HTTPException(401, "Inactive model or invalid key")
    release = (
        s.query(Release)
        .filter_by(endpoint=r.id)
        .order_by(Release.number.desc())
        .first()
    )
    if release:
        r = (
            s.query(Run)
            .filter_by(id=release.model, workspace=r.workspace, status="complete")
            .one()
        )
    if (
        s.query(Inference)
        .filter(
            Inference.run == r.id,
            Inference.public.is_(True),
            Inference.created
            >= datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=1),
        )
        .count()
        >= 60
    ):
        raise HTTPException(429)
    return r


def artifact(r):
    b = main.read(r.artifact)
    if hashlib.sha256(b).hexdigest() != r.checksum:
        raise HTTPException(409, "Artifact checksum mismatch")
    return b


def frame(r, s):
    from .studio import load_frame

    v = s.get(Version, r.version)
    return load_frame(v.key, s.get(Dataset, v.dataset).name)


class Explanation(BaseModel):
    method: Literal["shap", "lime"]
    record: dict[str, str | float | int | bool | None]


@router.post("/runs/{rid}/explain")
def explain_record(data: Explanation, r=Depends(ready), s: Session = Depends(main.db)):
    from ml_engine.explain import explain

    try:
        return explain(
            joblib.load(BytesIO(artifact(r))),
            frame(r, s),
            r.report,
            data.record,
            data.method,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)[:200])


@router.get("/runs/{rid}/drift")
def drift(threshold: float = 0.2, r=Depends(ready), s: Session = Depends(main.db)):
    from ml_engine.drift import compare

    if not 0 < threshold <= 10:
        raise HTTPException(422, "Choose a threshold from 0 to 10")
    if not r.reference:
        raise HTTPException(409, "Make an API prediction first")
    observations = (
        s.query(Inference.histogram)
        .filter_by(run=r.id, public=True, failed=False)
        .order_by(Inference.created.desc())
        .limit(500)
    )
    return compare(r.reference, [h for (h,) in observations if h], threshold=threshold)


def infer(r, data, s, public, response=None):
    from ml_engine.engine import predict

    start = time.perf_counter()
    failed = True
    histogram = None
    pending = None
    try:
        if any(set(row) != set(r.report["features"]) for row in data.records):
            raise ValueError("Supply exactly the trained feature names")
        model = joblib.load(BytesIO(artifact(r)))
        result = predict(model, data.records)
        if public:
            from ml_engine.drift import baseline, observe

            if not r.reference:
                r.reference = baseline(frame(r, s), r.report, model)
            histogram = observe(r.reference, data.records, result)
            if len(result) == 1:
                value = str(result[0]["prediction"])
                pending = (
                    main.digest(value)
                    if r.report["task"] == "classification"
                    else value
                )
        failed = False
        return result
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)[:200])
    finally:
        event = Inference(
            pending=pending,
            run=r.id,
            public=public,
            histogram=histogram,
            count=len(data.records),
            failed=failed,
            latency=1000 * (time.perf_counter() - start),
        )
        s.add(event)
        s.commit()
        if response is not None:
            response.headers["X-Prediction-ID"] = event.id
            response.headers["X-Model-Version"] = r.id


@router.post("/runs/{rid}/predict")
def playground(data: Inputs, r=Depends(ready), s: Session = Depends(main.db)):
    return infer(r, data, s, False)


@router.post("/v1/models/{rid}/predict")
@router.post("/v1/models/{rid}/batch-predict")
def serve(
    data: Inputs, response: Response, r=Depends(deployed), s: Session = Depends(main.db)
):
    return infer(r, data, s, True, response)


@router.get("/v1/models/{rid}/health")
def health(r=Depends(deployed)):
    artifact(r)
    return {"status": "available", "version": r.id}


@router.get("/v1/models/{rid}/metadata")
def metadata(r=Depends(deployed)):
    return {
        "schema": r.report["schema"],
        "target": r.config["target"],
        "algorithm": r.report["winner"],
    }


@router.get("/runs/{rid}/history")
def history(r=Depends(ready), s: Session = Depends(main.db)):
    return [
        {
            "created": i.created,
            "id": i.id,
            "pending": i.pending is not None,
            "count": i.count,
            "public": i.public,
            "failed": i.failed,
            "latency": i.latency,
        }
        for i in s.query(Inference)
        .filter_by(run=r.id)
        .order_by(Inference.created.desc())
        .limit(100)
    ]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1500)


@router.post("/runs/{rid}/ask")
def ask(data: Question, r=Depends(ready)):
    report = r.report
    q = data.question.lower()
    lead = report["leaderboard"][0]
    answer = f"{report['winner']} ranked first on validation {report['metric']} ({lead['score']:.4f} ± {lead['std']:.4f}). "
    if any(x in q for x in ("deploy", "api", "serve")):
        answer += f"Activate the model in Deployment, save the returned key privately and send records with X-API-Key to POST /api/v1/models/{r.id}/predict."
    elif any(x in q for x in ("feature", "important", "explain", "why")):
        answer += (
            "Top permutation effects: "
            + ", ".join(
                f"{i['feature']} ({i['importance']:.4f})"
                for i in report["importance"][:5]
            )
            + ". These are global associations and cannot explain a single prediction or establish causality."
        )
    elif "confusion" in q and "confusion_matrix" in report["test"]:
        answer += f"Rows are true labels, columns are predictions in class order {report['classes']}. Off-diagonal counts are mistakes. {report['test']['confusion_matrix']}"
    else:
        metrics = {
            k: v for k, v in report["test"].items() if isinstance(v, (float, int))
        }
        answer += f"Held-out results: {json.dumps(metrics)}. Compare against the baseline and check validation variability before tuning. A single split cannot establish overfitting."
    if model := os.getenv("OLLAMA_MODEL"):
        try:
            result = httpx.post(
                "http://127.0.0.1:11434/api/generate",
                timeout=25,
                json={
                    "model": model,
                    "stream": False,
                    "system": "Explain only the supplied experiment evidence. Avoid causal claims. Say when evidence is insufficient.",
                    "prompt": json.dumps(
                        {"question": data.question, "evidence": answer}
                    ),
                },
            )
            result.raise_for_status()
            return {"answer": result.json()["response"] + "\n\nEvidence: " + answer}
        except (httpx.HTTPError, KeyError, ValueError):
            answer = "Local LLM unavailable. " + answer
    return {"answer": answer}


@router.get("/runs/{rid}/pdf")
@router.get("/runs/{rid}/html")
@router.get("/runs/{rid}/bundle")
def download(request: Request, r=Depends(ready), s: Session = Depends(main.db)):
    from .reports import render

    version = s.get(Version, r.version)
    dataset = s.get(Dataset, version.dataset)
    project = s.get(Project, dataset.project)
    return render(
        request.url.path.split("/")[-1], r, version, dataset, project, artifact
    )
