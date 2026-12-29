import json

import pytest
from sklearn.datasets import load_iris

from ml_engine.drift import baseline, compare, observe
from ml_engine.engine import train


def test_aggregate_drift():
    df = load_iris(as_frame=True).frame
    df["secret"] = ["private-label", None] * 75
    model, report = train(df, "target", {"algorithms": ["linear"]})
    ref = baseline(df, report, model)
    assert ref["count"] == report["train_rows"]
    assert compare(ref, [])["prediction"]["psi"] is None
    equal = {
        "count": ref["count"],
        "features": [s["counts"] for s in ref["features"]],
        "prediction": ref["prediction"]["counts"],
    }
    assert compare(ref, [equal])["prediction"]["js"] == 0
    rows = [dict.fromkeys(report["features"])] * 30
    h = observe(ref, rows, [{"prediction": 0}] * 30)
    assert "private-label" not in json.dumps([ref, h], allow_nan=False)
    assert compare(ref, [h])["warning"]
    result = compare(ref, [h, h])
    assert result["retrain"] and result["prediction"]["drift"]
    assert result["features"][0]["missing_rate"] == 1
    assert result["count"] == 60
    with pytest.raises(ValueError):
        observe(ref, rows, [])
