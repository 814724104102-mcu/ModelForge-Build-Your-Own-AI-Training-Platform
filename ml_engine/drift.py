"""Aggregate-only drift. Hashed categorical bins pool categories and can collide.
Numeric cut points are training deciles. Bin zero always counts missing values.
"""

from hashlib import blake2b

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .engine import _prepare


def _counts(spec, values):
    edges = spec["edges"]
    bins = [0] * (17 if edges is None else len(edges) + 2)
    for value in values:
        if pd.isna(value) or (edges is not None and value == ""):
            index = 0
        elif edges is None:
            index = 1 + blake2b(str(value).encode(), digest_size=1).digest()[0] % 16
        else:
            index = 1 + int(np.searchsorted(edges, float(value), side="right"))
        bins[index] += 1
    return bins


def _profile(name, values, numeric):
    edges = None
    if numeric:
        valid = pd.Series(values, dtype=float).dropna()
        edges = (
            np.unique(valid.quantile(np.arange(1, 10) / 10)).tolist()
            if len(valid)
            else []
        )
    spec = {"feature": name, "edges": edges}
    spec["counts"] = _counts(spec, values)
    return spec


def baseline(df, report, pipeline):
    df = df.rename(columns=str)
    target = report["target"]
    labeled = df.dropna(subset=[target])
    cls = report["task"] == "classification"
    y = labeled[target]
    if cls:
        y = (
            y.astype("int64")
            if pd.api.types.is_numeric_dtype(y) and (y.astype(float) % 1 == 0).all()
            else y.astype(str)
        )
    train, _ = train_test_split(
        labeled,
        test_size=report["test_rows"],
        stratify=y if cls else None,
        random_state=report["seed"],
    )
    nums = [s["name"] for s in report["schema"] if s["type"] == "number"]
    x = _prepare(train[report["features"]], nums)
    return {
        "count": len(x),
        "features": [_profile(c, x[c], c in nums) for c in x],
        "prediction": _profile("prediction", pipeline.predict(x), not cls),
    }


def observe(baseline, records, predictions):
    if len(records) != len(predictions):
        raise ValueError("One prediction per record required")
    return {
        "count": len(records),
        "features": [
            _counts(s, (r[s["feature"]] for r in records)) for s in baseline["features"]
        ],
        "prediction": _counts(
            baseline["prediction"],
            (p["prediction"] if isinstance(p, dict) else p for p in predictions),
        ),
    }


def compare(baseline, list_of_histograms, threshold=0.2):
    """PSI with Jeffreys pseudocounts, JS divergence in bits. Suppress alerts below 50 samples."""
    if not 0 < threshold <= 10:
        raise ValueError("Invalid PSI threshold")
    total = sum(h["count"] for h in list_of_histograms)
    small = min(total, baseline["count"]) < 50

    def summarize(spec, counts):
        ref = np.asarray(spec["counts"], dtype=float)
        live = np.zeros_like(ref)
        for bins in counts:
            live += np.asarray(bins)
        if live.sum() != total:
            raise ValueError("Histogram count mismatch")
        psi = js = None
        if total:
            p = (ref + 0.5) / (ref.sum() + 0.5 * len(ref))
            q = (live + 0.5) / (live.sum() + 0.5 * len(live))
            mid = (p + q) / 2
            psi = float(np.sum((q - p) * np.log(q / p)))
            js = float(np.sum(p * np.log2(p / mid) + q * np.log2(q / mid)) / 2)
        return {
            "feature": spec["feature"],
            "psi": psi,
            "js": js,
            "missing_rate": float(live[0] / total) if total else None,
            "baseline_missing_rate": float(ref[0] / ref.sum()),
            "drift": not small and psi >= threshold,
        }

    features = [
        summarize(spec, (h["features"][i] for h in list_of_histograms))
        for i, spec in enumerate(baseline["features"])
    ]
    pred = summarize(
        baseline["prediction"], (h["prediction"] for h in list_of_histograms)
    )
    return {
        "count": total,
        "threshold": threshold,
        "warning": "Need 50 reference and live rows each for drift alerts."
        if small
        else None,
        "features": features,
        "prediction": pred,
        "retrain": any(s["drift"] for s in [*features, pred]),
    }
