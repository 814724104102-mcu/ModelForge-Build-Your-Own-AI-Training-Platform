import json

import pandas as pd
import pytest

from ml_engine.engine import predict, train
from ml_engine.explain import explain


@pytest.mark.parametrize("method", ["shap", "lime"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_explain(method, task):
    frame = pd.DataFrame({"x": range(60), "color": ["red", None, "blue"] * 20})
    frame["y"] = (
        frame.x * 3
        if task == "regression"
        else (frame.x > 30).map({True: "large", False: "small"})
    )
    model, report = train(frame, "y", {"task": task, "algorithms": ["linear"]})
    record = {"x": 58, "color": None}
    result = explain(model, frame, report, record, method)
    json.dumps(result, allow_nan=False)
    assert result["prediction"] == predict(model, [record])[0]["prediction"]
    assert result["contributions"][0]["feature"] == "x"
    assert result["contributions"][0]["value"] > 0
    if method == "shap":
        assert result["baseline"] + sum(
            i["value"] for i in result["contributions"]
        ) == pytest.approx(result["score"])
