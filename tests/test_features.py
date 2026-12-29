import hashlib
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from backend.exports import portable_files
from ml_engine.engine import predict, train


def frame():
    rng = np.random.default_rng(123)
    data = pd.DataFrame(rng.normal(size=(100, 4)), columns=list("abcd"))
    data["category"] = np.where(data.a > 0, "left", "right")
    data["target"] = data.a + data.b
    return data


@pytest.mark.parametrize("selection", ["pca", "mutual", "rfe", "trees"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_selection_fold_and_prediction(selection, task):
    df = frame()
    if task == "classification":
        df["target"] = (df.target > 0).astype(int)
    dev, test = train_test_split(
        df.index,
        test_size=20,
        random_state=42,
        stratify=df.target if task == "classification" else None,
    )
    df.loc[test, "d"] = 1e9
    df.loc[test, "category"] = "test-only"
    model, report = train(
        df, "target", {"task": task, "selection": selection, "algorithms": ["tree"]}
    )
    prep = model[0][0]
    assert prep.named_transformers_["numeric"][0].statistics_[3] == pytest.approx(
        df.loc[dev, "d"].median()
    )
    assert "test-only" not in prep.named_transformers_["category"][-1].categories_[0]
    assert model[-1].n_features_in_ < 6
    buf = BytesIO()
    joblib.dump(model, buf)
    records = df.drop(columns=["target"]).loc[test].to_dict("records")
    assert predict(model, records) == predict(
        joblib.load(BytesIO(buf.getvalue())), records
    )
    assert report["options"]["selection"] == selection


def test_selected_conversion_guard():
    df = frame().drop(columns="category")
    model, report = train(
        df, "target", {"task": "regression", "selection": "pca", "algorithms": ["tree"]}
    )
    buf = BytesIO()
    joblib.dump(model, buf)
    assert (
        portable_files(
            buf.getvalue(), report, hashlib.sha256(buf.getvalue()).hexdigest()
        )
        == {}
    )


def test_selection_limits():
    with pytest.raises(ValueError, match="dense CPU"):
        train(
            frame().assign(**{f"x{i}": "test" for i in range(20)}),
            "target",
            {"selection": "rfe"},
        )
