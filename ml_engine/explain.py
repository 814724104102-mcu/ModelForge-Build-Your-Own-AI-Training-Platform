"""Local attribution on original features via empirical replacement masks."""

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .engine import _prepare, predict


def explain(pipeline, df, report, record, method):
    """Explain a prediction relative to a small sample from its development fold.

    Each mask keeps the indicated fields of the record. Remaining values come
    jointly from a reference row, preserving dependence among hidden columns.
    """
    if method not in ("shap", "lime"):
        raise ValueError("Choose shap or lime")
    names = report["features"]
    k = len(names)
    if not 1 <= k <= 40:
        raise ValueError("Local explanations support 1–40 features")
    seed = report["seed"]
    valid = df.dropna(subset=[report["target"]])
    classification = report["task"] == "classification"
    dev, _ = train_test_split(
        valid,
        test_size=report["test_rows"],
        random_state=seed,
        stratify=valid[report["target"]] if classification else None,
    )
    references = (
        dev[names].sample(min(8, len(dev)), random_state=seed).reset_index(drop=True)
    )
    numeric = [s["name"] for s in report["schema"] if s["type"] == "number"]
    reference = _prepare(references, numeric)
    output = predict(pipeline, [record])[0]
    label = output["prediction"]
    if classification:
        if "probabilities" not in output:
            raise ValueError("Class explanations require predict_proba")
        index = list(pipeline.classes_).index(label)
        score = output["probabilities"][str(label)]
    else:
        score = label

    def evaluate(masks):
        # Limit rows per inference batch even for a dense one-hot pipeline.
        result = []
        for start in range(0, len(masks), 32):
            batch = masks[start : start + 32].astype(bool)
            frame = reference.iloc[
                np.tile(np.arange(len(reference)), len(batch))
            ].reset_index(drop=True)
            for j, name in enumerate(names):
                frame.loc[np.repeat(batch[:, j], len(reference)), name] = (
                    record[name]
                    if name not in numeric or record[name] is None
                    else float(record[name])
                )
            x = _prepare(frame, numeric)
            scores = (
                pipeline.predict_proba(x)[:, index]
                if classification
                else pipeline.predict(x)
            )
            result.extend(scores.reshape(-1, len(reference)).mean(axis=1))
        return np.asarray(result)

    with threadpool_limits(limits=1):
        if method == "shap":
            from shap import KernelExplainer

            local = KernelExplainer(evaluate, np.zeros((1, k)))
            weights = local.shap_values(np.ones(k), nsamples=256, l1_reg=0, silent=True)
            baseline = local.expected_value
        else:
            from lime.lime_base import LimeBase

            masks = np.random.default_rng(seed).integers(0, 2, size=(256, k))
            masks[0] = 1
            masks[1] = 0
            values = evaluate(masks)
            distances = np.sqrt(1 - masks.mean(axis=1))
            local = LimeBase(lambda d: np.exp(-np.square(d / 0.75)), random_state=seed)
            baseline, coefficients, _, _ = local.explain_instance_with_data(
                masks, values[:, None], distances, 0, k, feature_selection="none"
            )
            weights = dict(coefficients)
    return {
        "prediction": label,
        "score": score,
        "baseline": float(baseline),
        "contributions": sorted(
            [
                {"feature": name, "value": float(weights[i])}
                for i, name in enumerate(names)
            ],
            key=lambda item: abs(item["value"]),
            reverse=True,
        ),
        "method": method,
        "note": (
            "Predicted-class probability. " if classification else "Regression output. "
        )
        + (
            "Kernel SHAP relative to development references. "
            if method == "shap"
            else "Approximate LIME coefficients for retaining each input relative to the local intercept. "
        )
        + "Associations do not imply causation.",
    }
