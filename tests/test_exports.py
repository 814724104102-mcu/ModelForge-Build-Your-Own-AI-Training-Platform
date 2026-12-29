import hashlib
import json
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend import exports
from ml_engine.engine import _preprocessor
from ml_engine.neural import CPUClassifier, CPURegressor


def make(algorithm, cls):
    data = pd.DataFrame(
        {"Feature 1": np.linspace(-2, 2, 40), "other": np.arange(40, dtype=float)}
    )
    y = np.where(data["Feature 1"] > 0, "yes", "no") if cls else np.arange(40) ** 2
    if algorithm == "tree":
        estimator = (DecisionTreeClassifier if cls else DecisionTreeRegressor)(
            random_state=0
        )
    else:
        pytest.importorskip("torch")
        estimator = (CPUClassifier if cls else CPURegressor)("torch", 42, steps=2)
    model = make_pipeline(_preprocessor(data, list(data), {}), estimator).fit(data, y)
    buf = BytesIO()
    joblib.dump(model, buf)
    payload = buf.getvalue()
    report = {
        "winner": algorithm,
        "schema": [
            {"name": c, "type": "number", "example": float(data[c].iloc[0])}
            for c in data
        ],
    }
    return model, data, payload, report, hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize("cls", [True, False])
def test_onnx(cls):
    import onnxruntime as rt

    model, data, *args = make("tree", cls)
    files = exports.portable_files(*args)
    sess = rt.InferenceSession(files["model.onnx"], providers=["CPUExecutionProvider"])
    results = sess.run(None, {sess.get_inputs()[0].name: data.to_numpy(np.float32)})
    assert np.array_equal(results[0].reshape(-1), model.predict(data))
    assert json.loads(files["conversion.json"])["features"] == list(data)


@pytest.mark.parametrize("cls", [True, False])
def test_torch(cls):
    _, _, *args = make("torch", cls)
    files = exports.portable_files(*args)
    assert {
        "state_dict.pt",
        "preprocessor.joblib",
        "conversion.json",
        "network.json",
    } <= files.keys()
    assert json.loads(files["network.json"])["dimensions"] == [2, 32, 2 if cls else 1]


def test_corrupt_or_changed_export(monkeypatch):
    _, _, payload, report, checksum = make("tree", True)
    with pytest.raises(ValueError, match="checksum"):
        exports.portable_files(payload + b"x", report, checksum)

    def mismatch(*args):
        raise ValueError("label mismatch")

    monkeypatch.setattr(exports, "_verify", mismatch)
    assert exports.portable_files(payload, report, checksum) == {}
    report["schema"][0]["type"] = "category"
    assert exports.portable_files(payload, report, checksum) == {}


def test_report_retained_with_onnx():
    from types import SimpleNamespace
    from zipfile import ZipFile

    from backend.reports import render

    _, _, payload, report, checksum = make("tree", True)
    report.update(leaderboard=[], test={}, importance=[])
    run = SimpleNamespace(
        report=report, id="run", created="today", config={}, checksum=checksum
    )
    data = SimpleNamespace(name="source", rows=40, columns=["Feature 1", "other"])
    response = render("bundle", run, data, data, data, lambda r: payload)
    with ZipFile(BytesIO(response.body)) as bundle:
        assert bundle.read("report.pdf").startswith(b"%PDF")
        assert bundle.read("model.onnx")
        assert bundle.read("model.joblib") == payload
