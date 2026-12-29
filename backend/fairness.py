"""Descriptive subgroup comparisons on the original supervised holdout."""

from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session

from ml_engine.engine import _prepare

from . import main
from .registry import artifact, frame, ready

router = APIRouter(prefix="/api", tags=["Fairness"])


def compare(model, df, report, column, positive=None):
    target = report["target"]
    is_class = report["task"] == "classification"
    data = df.dropna(subset=[target]).reset_index(drop=True)
    if column not in data or column == target:
        raise ValueError("Select a non-target attribute")
    if data[column].nunique(dropna=False) > 30:
        raise ValueError("Choose a categorical attribute with up to 30 groups")
    labels = data[target]
    if is_class:
        numeric = (
            pd.api.types.is_numeric_dtype(labels)
            and (labels.astype(float) % 1 == 0).all()
        )
        labels = labels.astype("int64" if numeric else str)
        if positive is None:
            positive = str(report["classes"][-1])
        if positive not in map(str, report["classes"]):
            raise ValueError("Invalid outcome")
    else:
        labels = pd.to_numeric(labels).astype(float)
    # Match engine._train exactly, including the numeric class conversion.
    _, held = train_test_split(
        data.index,
        test_size=report["test_rows"],
        random_state=report["seed"],
        stratify=labels if is_class else None,
    )
    numeric_columns = [c["name"] for c in report["schema"] if c["type"] == "number"]
    x = _prepare(data.loc[held, report["features"]], numeric_columns)
    prediction = np.asarray(model.predict(x))
    truth = labels.loc[held].to_numpy()
    rows = []
    for group, idx in (
        data.loc[held]
        .groupby(column, dropna=False, observed=True, sort=False)
        .indices.items()
    ):
        if not len(idx):
            continue
        y = truth[idx]
        pred = prediction[idx]
        row = {"group": None if pd.isna(group) else str(group), "n": len(idx)}
        if is_class:
            actual = y.astype(str) == positive
            selected = pred.astype(str) == positive
            row.update(
                accuracy=float((pred == y).mean()),
                selection=float(selected.mean()),
                positives=int(actual.sum()),
                tpr=float(selected[actual].mean()) if actual.any() else None,
                fpr=float(selected[~actual].mean()) if (~actual).any() else None,
            )
        else:
            residual = pred - y
            row.update(mae=float(np.abs(residual).mean()), bias=float(residual.mean()))
        rows.append(row)
    gaps = {}
    for metric in (
        ("accuracy", "selection", "tpr", "fpr") if is_class else ("mae", "bias")
    ):
        values = [r[metric] for r in rows if r[metric] is not None]
        gaps[metric] = max(values) - min(values) if len(values) > 1 else None
    warnings = []
    if len(rows) < 2:
        warnings.append(
            "Only one group appears in the test set. No comparison is possible."
        )
    if len(rows) < data[column].nunique(dropna=False):
        warnings.append("Some groups are absent from the test set.")
    if any(r["n"] < 30 for r in rows):
        warnings.append(
            "At least one group has fewer than 30 observations. Estimates may be unstable."
        )
    if is_class and any(
        min(r["positives"], r["n"] - r["positives"]) < 10 for r in rows
    ):
        warnings.append(
            "Some groups have fewer than 10 positives or negatives. Treat rates cautiously. A dash means the denominator is zero or a gap cannot be calculated."
        )
    return {
        "groups": rows,
        "gaps": gaps,
        "warnings": warnings,
        "positive": positive,
        "included": column in report["features"],
    }


@router.get("/runs/{rid}/fairness")
def fairness(
    column: str | None = None,
    positive: str | None = None,
    r=Depends(ready),
    s: Session = Depends(main.db),
):
    df = frame(r, s)
    if column is None:
        return {
            "columns": [c for c in df if c != r.report["target"]],
            "classes": [str(c) for c in r.report["classes"]],
        }
    try:
        return compare(
            joblib.load(BytesIO(artifact(r))), df, r.report, column, positive
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)[:200]) from exc
