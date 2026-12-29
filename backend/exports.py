"""Optional conversion for trusted, checksum-verified server artifacts only."""

import hashlib
import json
import logging
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ml_engine.engine import _prepare


def _verify(model, frame, values, probabilities=None):
    expected = model.predict(frame)
    if hasattr(model, "classes_"):
        if not np.array_equal(expected, values):
            raise ValueError("Classification labels changed")
        if hasattr(model, "predict_proba") and not np.allclose(
            model.predict_proba(frame), probabilities, rtol=1e-4, atol=1e-5
        ):
            raise ValueError("Classification probabilities changed")
    elif not np.allclose(expected, values, rtol=1e-4, atol=1e-5):
        raise ValueError("Regression output changed")


def _onnx(model, frame):
    import onnxruntime as rt
    from skl2onnx import to_onnx

    # Restrict conversion to numeric pipelines where removing the column selector
    # is an identity operation. Preserve imputation/scaling in the portable graph.
    numeric = model[0].transformers_[0]
    if list(numeric[2]) != list(frame.columns):
        raise ValueError("Only numeric pipelines can be converted")
    pipeline = Pipeline([("prepare", numeric[1]), ("model", model[-1])])
    features = frame.to_numpy(dtype=np.float32)
    options = {id(model[-1]): {"zipmap": False}} if hasattr(model, "classes_") else None
    graph = to_onnx(pipeline, features[:1], options=options, target_opset=18)
    payload = graph.SerializeToString()
    opts = rt.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = rt.InferenceSession(payload, opts, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: features})
    _verify(
        model, frame, outputs[0].reshape(-1), outputs[1] if len(outputs) > 1 else None
    )
    return {"model.onnx": payload}


def _torch(model, frame):
    import torch
    from torch import nn

    estimator = model[-1]
    classes = getattr(estimator, "classes_", None)
    dims = [estimator.n_features_in_, 32, len(classes) if classes is not None else 1]
    state, prep = BytesIO(), BytesIO()
    torch.save(estimator.model_.state_dict(), state)
    joblib.dump(model[0], prep)
    with torch.random.fork_rng(devices=[]):
        restored = nn.Sequential(nn.Linear(*dims[:2]), nn.ReLU(), nn.Linear(*dims[1:]))
    restored.load_state_dict(
        torch.load(BytesIO(state.getvalue()), map_location="cpu", weights_only=True)
    )
    restored.eval()
    with torch.no_grad():
        data = joblib.load(BytesIO(prep.getvalue())).transform(frame)
        result = restored(torch.as_tensor(data, dtype=torch.float32))
        if classes is not None:
            probabilities = result.softmax(1).numpy()
            _verify(model, frame, classes[probabilities.argmax(axis=1)], probabilities)
        else:
            _verify(
                model,
                frame,
                result.numpy().ravel() * estimator.scale_ + estimator.mean_,
            )
    config = {
        "dimensions": dims,
        "activation": "ReLU",
        "classes": classes.tolist() if classes is not None else None,
        "mean": getattr(estimator, "mean_", None),
        "scale": getattr(estimator, "scale_", None),
    }
    return {
        "state_dict.pt": state.getvalue(),
        "network.json": json.dumps(config).encode(),
        "preprocessor.joblib": prep.getvalue(),
    }


def portable_files(payload, report, checksum):
    """Never include a partially converted model, including on converter errors."""
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("Artifact checksum mismatch")
    winner = report["winner"]
    if winner not in {
        "torch",
        "linear",
        "tree",
        "forest",
        "ols",
        "lasso",
        "elastic",
        "boost",
        "knn",
        "naive_bayes",
        "svm",
        "extra_trees",
        "mlp",
    }:
        return {}
    schema = report["schema"]
    if winner != "torch" and any(f["type"] != "number" for f in schema):
        return {}
    try:
        pipeline = joblib.load(BytesIO(payload))
        example = {f["name"]: f["example"] for f in schema}
        numeric = [f["name"] for f in schema if f["type"] == "number"]
        rows = [example, dict.fromkeys(example)]
        rng = np.random.default_rng(42)
        for _ in range(32):
            row = example.copy()
            for key in numeric:
                base = float(example[key] or 0)
                row[key] = base + rng.normal() * max(1, abs(base))
            rows.append(row)
        frame = _prepare(pd.DataFrame(rows), numeric)
        converted = (_torch if winner == "torch" else _onnx)(pipeline, frame)
    except Exception as exc:  # noqa: BLE001 - optional formats must fail closed
        logging.getLogger(__name__).warning(
            "Omitted portable export (%s)", type(exc).__name__
        )
        return {}
    manifest = {
        "features": list(frame.columns),
        "probes": len(rows),
        "rtol": 1e-4,
        "atol": 1e-5,
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in converted.items()},
    }
    return {**converted, "conversion.json": json.dumps(manifest, indent=2).encode()}
