from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from . import main
from .registry import drift, frame, ready
from .studio import quality

router = APIRouter(prefix="/api")


def bounded(value):
    return round(100 * max(0, min(1, value)), 1)


@router.get("/runs/{rid}/insights")
def insights(r=Depends(ready), s: Session = Depends(main.db)):
    rep = r.report
    board = rep["leaderboard"]
    lead = board[0]
    validation = lead["score"]
    metric = rep["metric"]
    scale = 1
    if metric == "neg_mae":
        held = -rep["test"]["mae"]
        base = next(row for row in board if row["algorithm"] == "baseline")
        scale = max(abs(base["score"]), 1e-12)
        validation_score = 1 + validation / scale
    else:
        held = rep["test"][metric]
        validation_score = validation
    components = {
        "Validation": bounded(validation_score),
        "Generalization": bounded(1 - abs(validation - held) / scale),
        "Stability": bounded(1 - lead["std"] / scale),
        "Data quality": quality(frame(r, s))["score"],
        "Inference efficiency": bounded(1 / (1 + rep["latency_ms"] / 10)),
    }
    if r.reference:
        report = drift(0.2, r, s)
        if not report["warning"]:
            values = [
                v["psi"]
                for v in [*report["features"], report["prediction"]]
                if v["psi"] is not None
            ]
            if values:
                components["Distribution stability"] = bounded(1 - max(values))
    return {
        "components": components,
        "score": round(sum(components.values()) / len(components), 1),
        "seconds": sum(v["seconds"] for v in board),
        "bytes": rep["model_bytes"],
        "memory": r.progress.get("memory"),
        "latency": rep["latency_ms"],
        "tracking": rep.get("tracking"),
    }
