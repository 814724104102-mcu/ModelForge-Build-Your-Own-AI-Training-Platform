"""Optional private MLflow mirror. No MLflow import on the default local path."""

import os
from importlib.metadata import version


def track(run_id, config, report, model):
    """Log validation and held-out metrics separately and register this fitted pipeline."""
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return None

    import mlflow
    import mlflow.sklearn

    # UUID dataset versions keep model names tenant-independent and stable across replays.
    model_name = f"forge-{config['version']}"
    experiment = mlflow.set_experiment("ModelForge")
    with mlflow.start_run(
        experiment_id=experiment.experiment_id, run_name=str(run_id)
    ) as run:
        mlflow.set_tags({"modelforge.run_id": str(run_id), "winner": report["winner"]})
        mlflow.log_params(
            {k: v for k, v in config.items() if isinstance(v, (int, float, str, bool))}
        )
        mlflow.log_dict(config, "configuration.json")
        mlflow.log_dict(report["leaderboard"], "validation.json")
        mlflow.log_dict(report["importance"], "importance.json")
        mlflow.log_dict(
            [{k: col[k] for k in ("name", "type")} for col in report["schema"]],
            "schema.json",
        )
        mlflow.log_metrics(
            {
                f"test.{k}": v
                for k, v in report["test"].items()
                if isinstance(v, (float, int))
            }
        )
        for item in report["leaderboard"]:
            mlflow.log_metrics(
                {
                    f"validation.{item['algorithm']}.{metric}": item[metric]
                    for metric in ("score", "std", "seconds")
                }
            )
        for i, trial in enumerate(report["trials"]):
            mlflow.log_metric(f"trial.{trial['algorithm']}", trial["score"], step=i)
        deps = ["scikit-learn", "numpy", "pandas", "scipy", "skops", "joblib"]
        info = mlflow.sklearn.log_model(
            model,
            name="pipeline",
            # Only generated pipelines from the private training worker reach this path.
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
            registered_model_name=model_name,
            pip_requirements=[f"{dep}=={version(dep)}" for dep in deps],
        )
        return {
            "run_id": run.info.run_id,
            "name": model_name,
            "version": str(info.registered_model_version),
            "model_uri": info.model_uri,
        }
