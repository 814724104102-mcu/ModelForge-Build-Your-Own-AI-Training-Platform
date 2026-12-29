"""Private, immutable data exploration and deterministic row transformations."""

import json
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import UUID

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import main
from .database import Activity, Dataset, Project, Run, Version
from .main import db, upload, workspace

router = APIRouter(prefix="/api", tags=["Data studio"])


def load_frame(key, name):
    return main.load_frame(main.read(key), Path(name).suffix.lower())


def source(s, w, vid):
    row = (
        s.query(Version, Dataset)
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w, Version.id == str(vid))
        .first()
    )
    if not row:
        raise HTTPException(404)
    v, d = row
    if v.rows * len(v.columns) > 3_000_000:
        raise HTTPException(413, "Explorer supports up to 3 million cells")
    df = load_frame(v.key, d.name)
    try:
        df.duplicated()
        for col in df:
            df[col].nunique()
    except TypeError:
        raise HTTPException(422, "Flatten nested fields before exploring")
    return d, df


@router.post("/files/{vid}/delete")
def delete_version(vid: UUID, w=Depends(workspace), s: Session = Depends(db)):
    version = (
        s.query(Version)
        .join(Dataset)
        .join(Project)
        .filter(Project.workspace == w, Version.id == str(vid))
        .with_for_update(of=Version)
        .first()
    )
    if not version:
        raise HTTPException(404)
    key = version.key
    in_use = s.query(Run).filter(Run.version == str(vid)).exists()
    deleted = (
        s.query(Version)
        .filter(Version.id == str(vid), ~in_use)
        .delete(synchronize_session=False)
    )
    if not deleted:
        raise HTTPException(
            409, "A training run references this version. Keep it for reproducibility."
        )
    s.add(Activity(workspace=w, action=f"Deleted dataset version {vid}"))
    s.commit()
    main.remove_object(key)
    return True


def persist(s, w, pid, df, name):
    return upload(
        UUID(str(pid)),
        UploadFile(BytesIO(df.to_csv(index=False).encode()), filename=name),
        w,
        s,
    )


@router.post("/projects/{pid}/samples/{name}")
def sample(
    pid: UUID,
    name: Literal["iris", "wine", "churn", "housing", "students", "demand"],
    w=Depends(workspace),
    s: Session = Depends(db),
):
    if not s.query(Project).filter_by(workspace=w, id=str(pid)).first():
        raise HTTPException(404)
    if name in ("iris", "wine"):
        from sklearn.datasets import load_iris, load_wine

        ds = (load_iris if name == "iris" else load_wine)(as_frame=True)
        df = ds.data.copy()
        df["species" if name == "iris" else "cultivar"] = ds.target_names[ds.target]
        return persist(s, w, pid, df, name + ".csv")
    rng = np.random.default_rng(29)
    n = 500
    if name == "demand":
        t = np.arange(n)
        df = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=n),
                "orders": (
                    30 + t * 0.15 + 7 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 4, n)
                )
                .round()
                .astype(int),
            }
        )
    elif name == "churn":
        months = rng.integers(1, 72, n)
        plan = rng.choice(["basic", "plus", "pro"], n)
        tickets = rng.poisson(2, n)
        df = pd.DataFrame(
            {
                "months": months,
                "plan": plan,
                "tickets": tickets,
                "churn": np.where(
                    0.65 * tickets
                    - 0.04 * months
                    + 0.6 * (plan == "basic")
                    + rng.logistic(size=n)
                    > 1,
                    "yes",
                    "no",
                ),
            }
        )
    elif name == "housing":
        area = rng.integers(40, 240, n)
        age = rng.integers(0, 65, n)
        df = pd.DataFrame(
            {
                "area_m2": area,
                "age": age,
                "price": np.round(
                    115000 + area * 1800 - age * 1150 + rng.normal(0, 20000, n)
                ),
            }
        )
    else:
        hours = rng.uniform(0, 20, n).round(1)
        attendance = rng.integers(40, 101, n)
        df = pd.DataFrame(
            {
                "study_hours": hours,
                "attendance": attendance,
                "score": np.clip(
                    0.55 * attendance + 2 * hours + rng.normal(0, 9, n), 0, 100
                ).round(1),
            }
        )
    return persist(s, w, pid, df, "synthetic-" + name + ".csv")


def quality(df):
    dup = int(df.duplicated().sum())
    missing = int(df.isna().sum().sum())
    constant = int((df.nunique() <= 1).sum())
    score = round(
        100
        - 50 * missing / df.size
        - 30 * dup / len(df)
        - 20 * constant / len(df.columns),
        1,
    )
    return {
        "score": score,
        "duplicates": dup,
        "missing": missing,
        "constant": constant,
        "rows": len(df),
        "width": len(df.columns),
    }


def describe(x):
    observed = x.dropna()
    count = observed.nunique()
    numeric = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
    kind = "numeric" if numeric else "categorical"
    alerts = []
    if count <= 1:
        alerts.append("constant")
    if (
        count > 20
        and count == len(observed)
        and (not numeric or x.name.lower().endswith("id"))
    ):
        alerts.append("possible identifier")
    if not numeric and count > 50:
        alerts.append("high cardinality")
    if (
        not numeric
        and len(observed)
        and pd.to_datetime(
            observed.head(100), format="mixed", errors="coerce", utc=True
        )
        .notna()
        .mean()
        > 0.95
    ):
        kind = "date"
    values = observed.value_counts()
    if 1 < count <= 20 and values.iloc[-1] < values.iloc[0] / 4:
        alerts.append("imbalanced levels")
    stats = {"mode": str(values.index[0])[:100] if len(values) else None}
    if numeric and count:
        a = observed.astype(float)
        a = a[np.isfinite(a)]
        if len(a) != len(observed):
            alerts.append("non-finite values")
        if len(a):
            q1, q3 = a.quantile([0.25, 0.75])
            fence = 1.5 * (q3 - q1)
            stats.update(
                {
                    "mean": a.mean(),
                    "median": a.median(),
                    "σ": a.std(),
                    "variance": a.var(),
                    "Q1": q1,
                    "Q3": q3,
                    "min": a.min(),
                    "max": a.max(),
                    "skew": a.skew(),
                    "kurtosis": a.kurt(),
                    "IQR outliers": int((~a.between(q1 - fence, q3 + fence)).sum()),
                }
            )
    return {
        "name": x.name,
        "kind": kind,
        "dtype": str(x.dtype),
        "unique": count,
        "missing": int(x.isna().sum()),
        "flags": alerts,
        "stats": stats,
    }


def preview(df):
    return json.loads(df.head(10).to_json(orient="values", date_format="iso"))


@router.get("/files/{vid}/profile")
def profile(
    vid: UUID,
    page: int = 0,
    q: str = "",
    column: str = "",
    other: str = "",
    w=Depends(workspace),
    s: Session = Depends(db),
):
    _, df = source(s, w, vid)
    if page < 0 or len(q) > 150:
        raise HTTPException(422)
    x = df[column or df.columns[0]] if not column or column in df else None
    if x is None or (other and other not in df):
        raise HTTPException(422, "Unknown column")
    fields = [describe(df[c]) for c in df]
    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    hist = []
    if x.name in numeric and numeric[x.name].nunique() > 12:
        counts, edges = np.histogram(numeric[x.name].dropna(), bins=12)
        hist = [
            [f"{edges[i]:.3g} – {edges[i + 1]:.3g}", int(v)]
            for i, v in enumerate(counts)
        ]
    else:
        hist = [[str(k)[:100], int(v)] for k, v in x.value_counts().head(12).items()]
    pairs = []
    if x.name in numeric and other in numeric and x.name != other:
        pairs = numeric[[x.name, other]].dropna().head(500).values.tolist()
    corr = numeric.iloc[:, :20].corr()
    if other:
        for item in fields:
            name = item["name"]
            if name != other and (
                df[name].equals(df[other])
                or (
                    name in corr
                    and other in corr
                    and abs(corr.loc[name, other]) > 0.995
                )
            ):
                item["flags"].append("check for leakage")
    shown = df
    if q:
        shown = df[
            df.astype(str)
            .apply(lambda c: c.str.contains(q, regex=False, case=False, na=False))
            .any(axis=1)
        ]
    return json.loads(
        pd.Series(
            {
                "quality": quality(df),
                "fields": fields,
                "hist": hist,
                "pairs": pairs,
                "corr": corr.values.tolist(),
                "labels": corr.columns.tolist(),
                "matches": len(shown),
                "rows": preview(shown.iloc[page * 10 :]),
            }
        ).to_json()
    )


class Edit(BaseModel):
    op: Literal[
        "deduplicate",
        "drop_missing",
        "drop_column",
        "log1p",
        "square",
        "product",
        "year",
        "month",
        "numeric",
        "fill",
        "trim",
    ]
    column: str = ""
    other: str = ""
    value: str = Field(default="", max_length=150)
    commit: bool = False


@router.post("/files/{vid}/transform")
def transform(vid: UUID, edit: Edit, w=Depends(workspace), s: Session = Depends(db)):
    d, df = source(s, w, vid)
    before = quality(df)
    op, c = edit.op, edit.column
    if c not in df:
        raise HTTPException(422, "Choose a column")
    x = df[c]
    if op == "deduplicate":
        df = df.drop_duplicates()
    elif op == "drop_missing":
        df = df.dropna(subset=[c])
    elif op == "drop_column":
        df = df.drop(columns=c)
    elif op == "trim":
        df[c] = x.astype("string").str.strip()
    elif op == "fill":
        if not edit.value:
            raise HTTPException(422, "Specify a replacement")
        try:
            df[c] = x.fillna(
                float(edit.value) if pd.api.types.is_numeric_dtype(x) else edit.value
            )
        except (ValueError, TypeError):
            raise HTTPException(422, "Incompatible replacement")
    elif op in ("year", "month"):
        dates = pd.to_datetime(x, format="mixed", errors="coerce", utc=True)
        if dates.count() != x.count():
            raise HTTPException(422, "Invalid dates")
        df.insert(len(df.columns), new_name(df, c + "_" + op), getattr(dates.dt, op))
    else:
        try:
            values = pd.to_numeric(x, errors="raise").astype(float)
            if op == "log1p":
                if (values <= -1).any():
                    raise ValueError()
                values = np.log1p(values)
            if op == "square":
                values = values**2
            if op == "product":
                values *= pd.to_numeric(df[edit.other], errors="raise").astype(float)
            if not np.isfinite(values.dropna()).all():
                raise ValueError()
        except (ValueError, TypeError, KeyError):
            raise HTTPException(422, "Use numeric values in the valid range")
        name = (
            c
            if op == "numeric"
            else new_name(
                df, c + "_" + op + ("_" + edit.other if op == "product" else "")
            )
        )
        df[name] = values
    if df.empty or len(df.columns) > 500:
        raise HTTPException(422, "Result must retain rows and 1–500 columns")
    result = {
        "before": before,
        "after": quality(df),
        "columns": list(df),
        "rows": preview(df),
    }
    if edit.commit:
        name = f"{Path(d.name).stem[:115]}-{op}-{str(vid)[:8]}.csv"
        s.add(Activity(workspace=w, action=f"{op} on {vid!s} · {c}"[:200]))
        result["id"] = persist(s, w, d.project, df, name)
    return result


def new_name(df, name):
    if name in df:
        raise HTTPException(422, "Feature already exists")
    return name


class Analysis(BaseModel):
    method: Literal["kmeans", "hierarchical", "gmm", "dbscan", "isolation", "forecast"]
    features: list[str] = Field(default_factory=list, max_length=32)
    groups: int = Field(default=3, ge=2, le=20)
    epsilon: float = Field(default=0.5, gt=0, le=100)
    date: str = ""
    target: str = ""
    horizon: int = Field(default=7, ge=1, le=90)


def forecast(df, data):
    """Forecast a regular series with deterministic calendar and trend regressors."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, root_mean_squared_error

    if (
        not 15 <= len(df) <= 25000
        or data.date not in df
        or data.target not in df
        or data.date == data.target
    ):
        raise ValueError(
            "Choose a date and numeric target for a series with 15–25,000 observations"
        )
    if pd.api.types.is_numeric_dtype(df[data.date]):
        raise ValueError("Use ISO timestamps, not integer dates")
    dates = pd.to_datetime(df[data.date], utc=True, errors="coerce", format="mixed")
    values = pd.to_numeric(df[data.target], errors="coerce").astype(float)
    if dates.isna().any() or not np.isfinite(values).all():
        raise ValueError("Provide complete dates and finite numeric observations")
    series = pd.Series(values.to_numpy(), index=dates).sort_index()
    with pd.option_context("future.infer_freq_returns_offset", True):
        freq = pd.infer_freq(series.index)
    if freq is None:
        raise ValueError(
            "Use a regularly spaced series with one observation per timestamp"
        )
    future = pd.date_range(start=series.index[-1], periods=data.horizon + 1, freq=freq)[
        1:
    ]
    times = series.index.append(future)
    design = np.arange(len(times), dtype=float)[:, None]
    weekly = freq.freqstr == "D" and len(series) >= 35
    if weekly:
        phase = 2 * np.pi * times.day_of_week / 7
        design = np.column_stack([design, np.sin(phase), np.cos(phase)])
    split = int(0.8 * len(series))
    model = LinearRegression().fit(design[:split], series.iloc[:split])
    actual = series.iloc[split:]
    predicted = model.predict(design[split : len(series)])
    baseline = np.repeat(series.iloc[split - 1], len(actual))
    metrics = {
        "training rows": split,
        "holdout rows": len(actual),
        "holdout MAE": mean_absolute_error(actual, predicted),
        "holdout RMSE": root_mean_squared_error(actual, predicted),
        "last-value MAE": mean_absolute_error(actual, baseline),
        "last-value RMSE": root_mean_squared_error(actual, baseline),
    }
    model.fit(design[: len(series)], series)
    projected = model.predict(design[len(series) :])
    rows = [[d.isoformat(), float(p)] for d, p in zip(future, projected, strict=True)]
    return {
        "metrics": metrics,
        "columns": ["Forecast date (UTC)", data.target],
        "rows": rows,
        "note": "Linear trend"
        + (" with weekly seasonality" if weekly else "")
        + ". The last 20% is held out chronologically for comparison. Forecasts use a refit on the complete series.",
    }


def segments(df, data):
    from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import (
        calinski_harabasz_score,
        davies_bouldin_score,
        silhouette_score,
    )
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    fields = data.features
    if (
        not 5 <= len(df) <= 2000
        or not fields
        or len(set(fields)) != len(fields)
        or not set(fields) <= set(df.columns)
    ):
        raise ValueError(
            "Select 1–32 unique numeric features from a dataset with 5–2,000 rows"
        )
    x = (
        df[fields]
        .apply(pd.to_numeric, errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
    )
    if x.isna().all().any():
        raise ValueError("Each selected column needs a numeric value")
    x = StandardScaler().fit_transform(x.fillna(x.median()))
    note = "Exploratory fit on all rows with median imputation and standard scaling. Row numbers start at 1."
    if data.method == "isolation":
        model = IsolationForest(n_estimators=64, n_jobs=1, random_state=42).fit(x)
        score = -model.decision_function(x)
        return {
            "metrics": {"flagged": int((score > 0).sum()), "rows": len(x)},
            "columns": ["Row", "Anomaly score", "Flagged"],
            "rows": [
                [int(i) + 1, float(score[i]), bool(score[i] > 0)]
                for i in np.argsort(-score)
            ],
            "note": note
            + " Positive scores exceed the Isolation Forest threshold. Investigate flagged rows before removing them.",
        }
    if data.method != "dbscan" and (
        data.groups >= len(df) or data.groups > len(np.unique(x, axis=0))
    ):
        raise ValueError(
            "Request fewer groups than rows and no more than the number of distinct points"
        )
    model = {
        "kmeans": KMeans(n_clusters=data.groups, n_init=10, random_state=42),
        "hierarchical": AgglomerativeClustering(n_clusters=data.groups),
        "gmm": GaussianMixture(
            n_components=data.groups, random_state=42, covariance_type="diag"
        ),
        "dbscan": DBSCAN(eps=data.epsilon, min_samples=5, n_jobs=1),
    }[data.method]
    labels = model.fit_predict(x)
    mask = labels != -1
    groups = len(set(labels[mask]))
    metrics = {"clusters": groups, "noise": int((~mask).sum())}
    if 1 < groups < mask.sum():
        metrics.update(
            {
                "Silhouette": silhouette_score(x[mask], labels[mask]),
                "Davies–Bouldin": davies_bouldin_score(x[mask], labels[mask]),
                "Calinski–Harabasz": calinski_harabasz_score(x[mask], labels[mask]),
            }
        )
    else:
        note += " Cluster metrics require at least two groups and more assigned rows than groups."
    return {
        "metrics": metrics,
        "columns": ["Row", "Cluster"],
        "rows": [[i + 1, int(v) if v != -1 else "noise"] for i, v in enumerate(labels)],
        "note": note + " Cluster metrics exclude noise.",
    }


@router.post("/files/{vid}/analysis")
def analysis(vid: UUID, data: Analysis, w=Depends(workspace), s: Session = Depends(db)):
    from threadpoolctl import threadpool_limits

    _, df = source(s, w, vid)
    try:
        with threadpool_limits(limits=1):
            result = (
                forecast(df, data) if data.method == "forecast" else segments(df, data)
            )
            json.dumps(result, allow_nan=False)
            return result
    except (ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        raise HTTPException(422, str(exc)[:200]) from exc
