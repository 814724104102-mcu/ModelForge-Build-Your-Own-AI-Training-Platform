import numpy as np
import pytest
from sklearn.datasets import load_iris

from backend.tracking import track
from ml_engine.engine import train


def test_disabled(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert track(None, None, None, None) is None


def test_tracking_round_trip(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path}/tracking.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    iris = load_iris(as_frame=True)
    x = iris.data
    config = {
        "version": "test",
        "target": "target",
        "algorithms": ["tree"],
        "task": "classification",
    }
    model, report = train(iris.frame, "target", config)
    meta = track("test-run", config, report, model)
    client = MlflowClient(tracking_uri=uri)
    tracked = client.get_run(meta["run_id"])
    assert tracked.info.status == "FINISHED"
    assert tracked.data.metrics["test.accuracy"] == report["test"]["accuracy"]
    assert (
        tracked.data.metrics["validation.tree.score"]
        == report["leaderboard"][0]["score"]
    )
    assert (
        client.get_model_version(meta["name"], meta["version"]).run_id == meta["run_id"]
    )
    restored = mlflow.sklearn.load_model(f"models:/{meta['name']}/{meta['version']}")
    np.testing.assert_array_equal(restored.predict(x), model.predict(x))
