"""Project sharing and owner-approved releases."""

import math
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import main
from .database import (
    Activity,
    Dataset,
    Inference,
    Member,
    Project,
    Release,
    Run,
    Version,
    Workspace,
)
from .registry import Inputs, artifact, infer, ready

router = APIRouter(prefix="/api")


class Grant(BaseModel):
    workspace: UUID
    role: Literal["viewer", "reviewer", "remove"]


@router.get("/team")
def team(w=Depends(main.workspace), s: Session = Depends(main.db)):
    owned = s.query(Member).join(Project).filter(Project.workspace == w)
    shared = s.query(Member, Project).join(Project).filter(Member.workspace == w)
    entries = []
    for member, project in shared:
        models = (
            s.query(Run)
            .join(Version)
            .join(Dataset)
            .filter(
                Dataset.project == project.id,
                Run.status == "complete",
                Run.workspace == project.workspace,
            )
        )
        entries.append(
            {
                "id": project.id,
                "name": project.name,
                "role": member.role,
                "models": [
                    {
                        "id": m.id,
                        "winner": m.report["winner"],
                        "metric": m.report["metric"],
                        "validation": m.report["leaderboard"][0]["score"],
                        "features": m.report["features"]
                        if member.role == "reviewer"
                        else [],
                    }
                    for m in models
                ],
            }
        )
    return {
        "workspace": w,
        "members": [
            {"project": m.project, "workspace": m.workspace, "role": m.role}
            for m in owned
        ],
        "shared": entries,
    }


@router.post("/projects/{pid}/members")
def share(
    pid: UUID, data: Grant, w=Depends(main.workspace), s: Session = Depends(main.db)
):
    project = (
        s.query(Project).filter_by(id=str(pid), workspace=w).with_for_update().first()
    )
    if not project:
        raise HTTPException(404)
    dest = str(data.workspace)
    if w == dest or not s.get(Workspace, dest):
        raise HTTPException(422, "Enter another workspace's ID")
    m = s.query(Member).filter_by(workspace=dest, project=project.id).first()
    if data.role == "remove":
        if not m:
            raise HTTPException(404)
        s.delete(m)
    else:
        m = m or Member(project=project.id, workspace=dest)
        m.role = data.role
        s.add(m)
    s.add(Activity(workspace=w, action=f"Project {pid} · {data.role} · {dest}"))
    s.commit()
    return True


@router.post("/shared/{rid}/predict")
def review(
    rid: UUID, data: Inputs, w=Depends(main.workspace), s: Session = Depends(main.db)
):
    model = (
        s.query(Run)
        .join(Version)
        .join(Dataset)
        .join(Project)
        .join(Member, Member.project == Project.id)
        .filter(
            Run.id == str(rid),
            Run.status == "complete",
            Run.workspace == Project.workspace,
            Member.workspace == w,
            Member.role == "reviewer",
        )
        .first()
    )
    if not model:
        raise HTTPException(404)
    return infer(model, data, s, False)


class Promote(BaseModel):
    model: UUID
    revision: int


def contract(r):
    return (
        r.report["task"],
        r.config["target"],
        r.report["classes"],
        [(x["name"], x["type"]) for x in r.report["schema"]],
    )


def releases(s, r):
    return s.query(Release).filter_by(endpoint=r.id).order_by(Release.number.desc())


@router.get("/runs/{rid}/releases")
def versions(r=Depends(ready), s: Session = Depends(main.db)):
    candidates = s.query(Run).filter_by(
        workspace=r.workspace, status="complete", version=r.version
    )
    return {
        "models": [
            {"id": m.id, "winner": m.report["winner"]}
            for m in candidates
            if contract(m) == contract(r)
        ],
        "history": [
            {"number": a.number, "model": a.model, "created": a.created}
            for a in releases(s, r)
        ],
    }


@router.post("/runs/{rid}/releases")
def promote(data: Promote, r=Depends(ready), s: Session = Depends(main.db)):
    s.refresh(r, with_for_update=True)
    model = (
        s.query(Run)
        .filter_by(
            id=str(data.model),
            workspace=r.workspace,
            status="complete",
            version=r.version,
        )
        .first()
    )
    if not model:
        raise HTTPException(404)
    if contract(r) != contract(model):
        raise HTTPException(422, "Incompatible model schema")
    latest = releases(s, r).first()
    if data.revision != (latest.number if latest else 0):
        raise HTTPException(409, "Release changed. Reload before switching.")
    artifact(model)
    s.add(Release(endpoint=r.id, model=model.id, number=data.revision + 1))
    s.add(
        Activity(
            workspace=r.workspace, action=f"Endpoint {r.id} switched to {model.id}"
        )
    )
    s.commit()
    return True


class Feedback(BaseModel):
    label: str | int | float | bool


@router.post("/runs/{rid}/feedback/{iid}")
def feedback(
    iid: UUID, data: Feedback, r=Depends(ready), s: Session = Depends(main.db)
):
    row = (
        s.query(Inference)
        .filter_by(run=r.id, id=str(iid), public=True, failed=False)
        .with_for_update()
        .first()
    )
    if not row:
        raise HTTPException(404)
    if row.pending is None:
        raise HTTPException(
            409, "Only unlabeled single predictions can receive feedback"
        )
    label = str(data.label)
    if r.report["task"] == "classification":
        if label not in {str(v) for v in r.report["classes"]}:
            raise HTTPException(422, "Unknown class")
        value = float(main.digest(label) == row.pending)
    else:
        try:
            value = abs(float(label) - float(row.pending))
        except ValueError:
            raise HTTPException(422, "Expected numeric label")
        if not math.isfinite(value):
            raise HTTPException(422, "Expected finite error")
    if (
        not s.query(Inference)
        .filter(Inference.id == row.id, Inference.pending.is_not(None))
        .update({"pending": None, "outcome": value})
    ):
        raise HTTPException(409)
    s.commit()
    return True


@router.get("/runs/{rid}/performance")
def performance(r=Depends(ready), s: Session = Depends(main.db)):
    count, value = (
        s.query(func.count(Inference.outcome), func.avg(Inference.outcome))
        .filter_by(run=r.id, public=True)
        .one()
    )
    metric = "accuracy" if r.report["task"] == "classification" else "mae"
    reference = r.report["test"][metric]
    return {
        "metric": metric,
        "labeled": count,
        "observed": value,
        "held_out": reference,
        "degradation": None
        if not count
        else (reference - value if metric == "accuracy" else value - reference),
    }
