import json

import joblib
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from ml_engine.engine import predict, train


def test_selection_export(tmp_path):
    frame = load_iris(as_frame=True).frame
    frame["color"] = ["pink", None, "white"] * 50
    events = []
    model, report = train(frame, "target", {"seed": 2, "trials": 2}, events.append)
    assert report["task"] == "classification"
    assert report["test"]["accuracy"] > 0.8
    assert events[-1]["completed"] == events[-1]["total"] == 7
    json.dumps(report, allow_nan=False)
    row = {s["name"]: s["example"] for s in report["schema"]}
    row["color"] = "unseen"
    result = predict(model, [row])
    assert sum(result[0]["probabilities"].values()) == pytest.approx(1)
    artifact = tmp_path / "model.joblib"
    joblib.dump(model, artifact)
    assert predict(joblib.load(artifact), [row]) == result
    with pytest.raises(ValueError):
        predict(model, [{}])


def test_fold_preprocessing():
    df = pd.DataFrame({"x": range(50), "y": [3.1 * i for i in range(50)]})
    dev, test = train_test_split(df, test_size=10, random_state=42)
    df.loc[test.index, "x"] = 99999
    df.loc[dev.index[0], "x"] = None
    model, report = train(
        df, "y", {"algorithms": ["linear"], "mode": "balanced", "search": "grid"}
    )
    assert report["task"] == "regression"
    assert report["train_rows"] == 40
    assert (
        model[0].named_transformers_["numeric"][0].statistics_[0]
        == df.loc[dev.index, "x"].median()
    )
    assert len(report["trials"]) == 4
    assert "rmse" in report["test"]


@pytest.mark.parametrize("algorithm", ["voting", "stacking", "weighted"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_ensembles(algorithm, task):
    df = load_iris(as_frame=True).frame
    df["category"] = ["a", "b", None] * 50
    if task == "regression":
        df["target"] = df.iloc[:, 0] * 2.5
    fitted, report = train(df, "target", {"algorithms": [algorithm], "task": task})
    assert report["winner"] == algorithm
    row = {f["name"]: f["example"] for f in report["schema"]}
    assert "prediction" in predict(fitted, [row])[0]
    if algorithm == "stacking":
        assert fitted.cv.n_splits == 2


@pytest.mark.parametrize(
    "task,algorithms",
    [
        ("classification", ["naive_bayes", "extra_trees", "mlp"]),
        ("regression", ["ols", "elastic", "lasso", "mlp", "extra_trees"]),
    ],
)
def test_extra_algorithms(task, algorithms):
    df = load_iris(as_frame=True).frame
    df["category"] = ["a", "b", None] * 50
    _, report = train(df, "target", {"algorithms": algorithms, "task": task})
    assert {r["algorithm"] for r in report["leaderboard"]} == {"baseline", *algorithms}


@pytest.mark.parametrize("algorithm", ["torch", "xgboost", "lightgbm", "catboost"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_cpu_optional(algorithm, task, tmp_path):
    pytest.importorskip(algorithm)
    frame = load_iris(as_frame=True).frame
    if task == "classification":
        frame["target"] = frame.target.map({0: "red", 1: "orange", 2: "gold"})
    else:
        frame["target"] = frame.iloc[:, 0] * 2.5
    model, report = train(frame, "target", {"algorithms": [algorithm], "task": task})
    assert report["winner"] == algorithm
    artifact = tmp_path / "model.joblib"
    joblib.dump(model, artifact)
    row = {s["name"]: s["example"] for s in report["schema"]}
    assert predict(model, [row]) == predict(joblib.load(artifact), [row])


def test_reject_cancel():
    frame = load_iris(as_frame=True).frame

    def abort(_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        train(frame, "target", {}, abort)
    with pytest.raises(ValueError):
        train(frame.head(), "target", {})
