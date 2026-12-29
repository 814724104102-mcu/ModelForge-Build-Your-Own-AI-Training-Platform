"""Bounded, reproducible supervised model selection. No user-supplied estimators."""

import json
from functools import partial
from io import BytesIO
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectPercentile,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from .neural import OPTIONAL, candidate


def _clean(obj):
    # Convert numpy scalar labels, arrays, and metrics into JSON-native values.
    return json.loads(
        json.dumps(obj, default=lambda value: value.tolist(), allow_nan=False)
    )


def _prepare(frame, numeric):
    frame = frame.copy()
    for col in frame:
        if col in numeric:
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
            if np.isinf(frame[col]).any():
                raise ValueError("Remove infinite numeric values")
        else:
            values = frame[col].astype(str).astype(object)
            frame[col] = values.where(frame[col].notna(), np.nan)
    return frame


def predict(pipeline, records):
    if not isinstance(records, list) or not 1 <= len(records) <= 1000:
        raise ValueError("Provide between 1 and 1000 input records")
    features = list(pipeline.feature_names_in_)
    for row in records:
        if (
            not isinstance(row, dict)
            or set(row) != set(features)
            or not all(
                v is None or isinstance(v, (str, int, float)) for v in row.values()
            )
        ):
            raise ValueError(
                "Provide exactly the model features with scalar values or null"
            )
    representative = (
        pipeline.estimators_[0]
        if isinstance(
            pipeline,
            (VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor),
        )
        else pipeline
    )
    prep = representative[0]
    columns = prep if isinstance(prep, ColumnTransformer) else prep[0]
    x = _prepare(pd.DataFrame(records, columns=features), columns.transformers[0][2])
    result = [{"prediction": v} for v in pipeline.predict(x)]
    if hasattr(pipeline, "predict_proba"):
        for item, probs in zip(result, pipeline.predict_proba(x), strict=True):
            item["probabilities"] = {
                str(c): p for c, p in zip(pipeline.classes_, probs, strict=True)
            }
    return _clean(result)


def _preprocessor(x, numeric, opts):
    strategy = opts.get("impute", "median")
    if strategy == "knn" and len(x) > 5000:
        raise ValueError("KNN imputation limited to 5000 rows")
    imputer = (
        KNNImputer(keep_empty_features=True)
        if strategy == "knn"
        else SimpleImputer(strategy=strategy, keep_empty_features=True)
    )
    scale = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }[opts.get("scale", "standard")]
    encode = (
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        if opts.get("encoding") == "ordinal"
        else OneHotEncoder(handle_unknown="ignore", max_categories=32)
    )
    return ColumnTransformer(
        [
            ("numeric", make_pipeline(imputer, scale), numeric),
            (
                "category",
                make_pipeline(
                    SimpleImputer(
                        strategy="constant",
                        fill_value="[missing]",
                        keep_empty_features=True,
                    ),
                    encode,
                ),
                [c for c in x if c not in numeric],
            ),
        ],
        sparse_threshold=1.0,
    )


def _selection(prep, x, numeric, y, cls, options, seed):
    method = options.get("selection", "none")
    if method == "none":
        return prep
    if method not in {"pca", "mutual", "rfe", "trees"}:
        raise ValueError("Unknown feature selection strategy")
    if x.shape[1] < 2:
        raise ValueError("Feature selection requires at least two input columns")
    # Estimate worst-case expansion using schema only. No category counts or
    # learned statistics are fit outside the validation folds.
    cap = 1 if options.get("encoding") == "ordinal" else 32
    width = len(numeric) + cap * (x.shape[1] - len(numeric))
    if width > 512 or len(x) * width > 2_000_000 or len(x) > 20_000:
        raise ValueError(
            "Feature selection exceeds the dense CPU limit. Reduce columns or use ordinal encoding."
        )
    if method == "pca":
        selector = PCA(n_components=0.95, svd_solver="full")
    elif method == "mutual":
        if cls and y.value_counts().min() < 4:
            raise ValueError(
                "Mutual information needs four development examples per class"
            )
        score = mutual_info_classif if cls else mutual_info_regression
        selector = SelectPercentile(
            partial(score, random_state=seed, n_neighbors=2), percentile=50
        )
    elif method == "rfe":
        estimator = (
            LogisticRegression(max_iter=500, random_state=seed) if cls else Ridge()
        )
        selector = RFE(estimator, n_features_to_select=0.5, step=0.25)
    else:
        trees = ExtraTreesClassifier if cls else ExtraTreesRegressor
        selector = SelectFromModel(
            trees(n_estimators=32, max_depth=12, n_jobs=1, random_state=seed),
            threshold="mean",
        )
    return make_pipeline(prep.set_params(sparse_threshold=0.0), selector)


def _candidates(cls, seed, balanced):
    weight = {"class_weight": "balanced"} if cls and balanced else {}
    return {
        "baseline": (
            DummyClassifier(strategy="prior") if cls else DummyRegressor(),
            {},
        ),
        "linear": (
            LogisticRegression(max_iter=1000, random_state=seed, **weight)
            if cls
            else Ridge(solver="lsqr"),
            {"alpha": [1.0, 0.1, 10.0, 0.01, 100.0]},
        ),
        "tree": (
            (DecisionTreeClassifier if cls else DecisionTreeRegressor)(
                random_state=seed, **weight
            ),
            {"max_depth": [6, 3, 10, None], "min_samples_leaf": [1, 2, 4]},
        ),
        "forest": (
            (RandomForestClassifier if cls else RandomForestRegressor)(
                random_state=seed, n_jobs=1, **weight
            ),
            {"n_estimators": [48, 24, 96], "max_depth": [None, 6, 12]},
        ),
        "knn": (
            (KNeighborsClassifier if cls else KNeighborsRegressor)(),
            {"n_neighbors": [3, 1], "weights": ["uniform", "distance"]},
        ),
        "boost": (
            (GradientBoostingClassifier if cls else GradientBoostingRegressor)(
                random_state=seed
            ),
            {"n_estimators": [50, 100], "learning_rate": [0.1, 0.05, 0.2]},
        ),
        "svm": (
            SVC(random_state=seed, **weight) if cls else SVR(),
            {"C": [1.0, 0.1, 10.0], "kernel": ["rbf", "linear"]},
        ),
        "extra_trees": (
            (ExtraTreesClassifier if cls else ExtraTreesRegressor)(
                random_state=seed, n_jobs=1, n_estimators=48, **weight
            ),
            {"max_depth": [None, 6, 12]},
        ),
        "mlp": (
            (MLPClassifier if cls else MLPRegressor)(
                hidden_layer_sizes=(32,),
                solver="lbfgs",
                random_state=seed,
                max_iter=300,
            ),
            {"alpha": [0.001, 0.01, 0.1]},
        ),
        "naive_bayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-7, 1e-5]}),
        "lasso": (Lasso(max_iter=5000), {"alpha": [0.01, 0.1, 1.0]}),
        "elastic": (
            ElasticNet(max_iter=5000),
            {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.5, 0.1, 0.9]},
        ),
        "ols": (LinearRegression(), {}),
        "voting": (None, {}),
        "weighted": (None, {"forest_weight": [2.0, 0.5, 3.0]}),
        "stacking": (None, {}),
    }


def _build(name, params, candidates, prep, cls, seed):
    if name not in {"voting", "weighted", "stacking"}:
        transform = clone(prep)
        if name in ("naive_bayes", *OPTIONAL) and isinstance(
            transform, ColumnTransformer
        ):
            transform.set_params(sparse_threshold=0.0)
        return make_pipeline(transform, clone(candidates[name][0]).set_params(**params))
    # Each member carries its own preprocessing, so even the inner out-of-fold
    # predictions for the stacking meta-estimator cannot see validation rows.
    members = [
        (key, make_pipeline(clone(prep), clone(candidates[key][0])))
        for key in ("linear", "forest")
    ]
    members[1][1][-1].set_params(n_estimators=32)
    if name == "stacking":
        inner = (StratifiedKFold if cls else KFold)(2, shuffle=True, random_state=seed)
        return (StackingClassifier if cls else StackingRegressor)(
            members, cv=inner, n_jobs=1
        )
    weights = [1.0, params.get("forest_weight", 1.0)]
    return (
        VotingClassifier(members, voting="soft", weights=weights, n_jobs=1)
        if cls
        else VotingRegressor(members, weights=weights, n_jobs=1)
    )


def _evaluate(model, x, y, cls):
    start = perf_counter()
    pred = model.predict(x)
    elapsed = (perf_counter() - start) * 1000 / len(x)
    if cls:
        precision, recall, f1, _ = metrics.precision_recall_fscore_support(
            y, pred, average="weighted", zero_division=0
        )
        out = {
            "accuracy": metrics.accuracy_score(y, pred),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "balanced_accuracy": metrics.balanced_accuracy_score(y, pred),
            "confusion_matrix": metrics.confusion_matrix(
                y, pred, labels=model.classes_
            ),
        }
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x)
            out["log_loss"] = metrics.log_loss(y, proba, labels=model.classes_)
            if len(np.unique(y)) == len(model.classes_):
                if len(model.classes_) == 2:
                    out["roc_auc"] = metrics.roc_auc_score(y, proba[:, 1])
                    p, r, _ = metrics.precision_recall_curve(
                        y, proba[:, 1], pos_label=model.classes_[1]
                    )
                    step = max(1, len(p) // 100)
                    out["precision_recall"] = {
                        "precision": p[::step],
                        "recall": r[::step],
                    }
                else:
                    out["roc_auc"] = metrics.roc_auc_score(y, proba, multi_class="ovr")
    else:
        mse = metrics.mean_squared_error(y, pred)
        out = {
            "mae": metrics.mean_absolute_error(y, pred),
            "mse": mse,
            "rmse": np.sqrt(mse),
            "r2": metrics.r2_score(y, pred),
            "residuals": (np.asarray(y) - pred)[:200],
        }
        if (np.abs(y) > 1e-8).all():
            out["mape"] = metrics.mean_absolute_percentage_error(y, pred)
    return out, elapsed


def _study(options, seed, space):
    method = options.get("search", "tpe")
    if method == "grid" and space:
        sampler = optuna.samplers.GridSampler(space, seed=seed)
    elif method == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=2)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    if method != "grid" and space:
        study.enqueue_trial({k: v[0] for k, v in space.items()})
    return study


def train(df, target, options, progress=lambda _: None):
    """Return a standard sklearn Pipeline fitted only on the development split."""
    with threadpool_limits(limits=1):
        return _train(df, target, options, progress)


def _train(df, target, options, progress):
    df = df.copy()
    df.columns = df.columns.map(str)
    if target not in df or not df.columns.is_unique:
        raise ValueError("Choose one valid target column")
    features = [c for c in df if c != target and c not in options.get("exclude", [])]
    if not features:
        raise ValueError("Select at least one input feature")
    if len(df) > 100000 or len(features) > 100 or len(df) * len(features) > 2000000:
        raise ValueError(
            "Local CPU limit is 100,000 rows, 100 features and 2 million cells"
        )
    valid = df.dropna(subset=[target])
    y = valid[target]
    if len(y) < 10 or y.nunique() < 2:
        raise ValueError("Provide at least 10 labeled rows with a varying target")
    seed = int(options.get("seed", 42))
    task = options.get("task", "auto")
    if task == "auto":
        numeric_target = pd.api.types.is_numeric_dtype(y)
        few = y.nunique() <= min(20, len(y) // 3)
        discrete = numeric_target and (y.astype(float) % 1 == 0).all()
        task = (
            "classification"
            if not numeric_target or (few and discrete)
            else "regression"
        )
    if task not in ("classification", "regression"):
        raise ValueError("Choose classification or regression")
    cls = task == "classification"
    if cls:
        if not pd.api.types.is_numeric_dtype(y) or not (y.astype(float) % 1 == 0).all():
            y = y.astype(str)
        else:
            y = y.astype("int64")
        if y.nunique() > 100 or y.value_counts().min() < 3:
            raise ValueError(
                "Use at least three examples per class and at most 100 classes"
            )
    else:
        y = pd.to_numeric(y).astype(float)
        if not np.isfinite(y).all():
            raise ValueError("Regression targets must be finite")
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(valid[c])]
    x = _prepare(valid[features], numeric)
    size = max(int(np.ceil(0.2 * len(y))), y.nunique() if cls else 2)
    xdev, xtest, ydev, ytest = train_test_split(
        x, y, test_size=size, stratify=y if cls else None, random_state=seed
    )
    mode = options.get("mode", "quick")
    nfolds = {"quick": 2, "balanced": 3, "advanced": 5}[mode]
    if cls:
        nfolds = min(nfolds, int(ydev.value_counts().min()))
    if nfolds < 2:
        raise ValueError("Insufficient training rows per class")
    nfolds = min(nfolds, len(ydev) // 2)
    splits = (StratifiedKFold if cls else KFold)(
        n_splits=nfolds, shuffle=True, random_state=seed
    )
    metric = options.get("metric") or ("accuracy" if cls else "r2")
    scoring = (
        {
            "accuracy": "accuracy",
            "f1": "f1_weighted",
            "balanced_accuracy": "balanced_accuracy",
        }
        if cls
        else {"r2": "r2", "neg_mae": "neg_mean_absolute_error"}
    ).get(metric)
    if not scoring:
        raise ValueError("Metric incompatible with task")
    prep = _preprocessor(xdev, numeric, options)
    prep = _selection(prep, xdev, numeric, ydev, cls, options, seed)
    candidates = _candidates(cls, seed, options.get("balance"))
    defaults = ["linear", "tree", "forest"]
    if mode != "quick":
        defaults.extend(["knn", "boost"])
    if mode == "advanced":
        defaults.extend(["svm", "weighted"])
    requested = options.get("algorithms") or defaults
    names = list(dict.fromkeys(["baseline", *requested]))
    exclusions = {}
    for name in names.copy():
        if name in OPTIONAL:
            estimated_cells = len(y) * (
                len(numeric) + 32 * (len(features) - len(numeric))
            )
            if estimated_cells > 5000000 or (name == "torch" and len(y) > 20000):
                exclusions[name] = "Excluded by the dense CPU input limit"
                names.remove(name)
                continue
            try:
                candidates[name] = candidate(name, cls, seed)
            except (ImportError, OSError):
                exclusions[name] = (
                    f"Install {name} and its CPU runtime to select this estimator"
                )
                names.remove(name)
                continue
        if name not in candidates:
            raise ValueError("Unknown algorithm")
        if (cls and name in {"ols", "lasso", "elastic"}) or (
            not cls and name == "naive_bayes"
        ):
            exclusions[name] = "Incompatible with the selected task"
            names.remove(name)
            continue
        if name == "stacking" and cls and ydev.value_counts().min() < 4:
            exclusions[name] = (
                "Stacking requires four development examples per class for nested validation"
            )
            names.remove(name)
            continue
        if (
            name == "naive_bayes"
            and len(y) * (len(numeric) + 32 * (len(features) - len(numeric))) > 5000000
        ) or (name in {"mlp", "stacking"} and len(y) > 5000):
            exclusions[name] = "Excluded by the local memory or compute limit"
            names.remove(name)
            continue
        if (name in ("svm", "knn") and len(y) > 5000) or (
            name == "boost" and (len(y) > 20000 or (cls and ydev.nunique() > 10))
        ):
            names.remove(name)
            exclusions[name] = "Excluded by the CPU budget for this row or class count"
    if len(names) < 2:
        raise ValueError(
            "Select at least one suitable estimator. " + "; ".join(exclusions.values())
        )
    budget = max(
        1,
        min(
            20,
            int(
                options.get("trials")
                or {"quick": 1, "balanced": 3, "advanced": 8}[mode]
            ),
        ),
    )
    counts = {
        name: min(budget, int(np.prod([len(v) for v in candidates[name][1].values()])))
        for name in names
    }
    trials = []
    board = []
    total = sum(counts.values())
    for name in names:
        _, space = candidates[name]
        start = perf_counter()
        study = _study(options, seed, space)

        def objective(trial, name=name, space=space):
            progress({"algorithm": name, "completed": len(trials), "total": total})
            params = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
            pipe = _build(name, params, candidates, prep, cls, seed)
            scores = cross_val_score(
                pipe,
                xdev,
                ydev,
                cv=splits,
                scoring=scoring,
                n_jobs=1,
                error_score="raise",
            )
            score = float(scores.mean())
            if not np.isfinite(score):
                raise ValueError("Non-finite validation score")
            trial.set_user_attr("std", float(scores.std()))
            trials.append({"algorithm": name, "score": score, "params": params})
            progress(
                {
                    "algorithm": name,
                    "completed": len(trials),
                    "total": total,
                    "score": score,
                }
            )
            return score

        study.optimize(objective, n_trials=counts[name])
        board.append(
            {
                "algorithm": name,
                "score": study.best_value,
                "std": study.best_trial.user_attrs["std"],
                "params": study.best_params,
                "seconds": perf_counter() - start,
            }
        )
    board.sort(key=lambda r: -r["score"])
    best = board[0]
    winner = best["algorithm"]
    model = _build(winner, best["params"], candidates, prep, cls, seed)
    model.fit(xdev, ydev)
    test, latency = _evaluate(model, xtest, ytest, cls)
    importance = permutation_importance(
        model,
        xtest,
        ytest,
        scoring=scoring,
        random_state=seed,
        n_repeats=3,
        n_jobs=1,
        max_samples=min(500, len(xtest)),
    )
    ranking = sorted(
        [
            {"feature": f, "importance": v}
            for f, v in zip(features, importance.importances_mean, strict=True)
        ],
        key=lambda r: -r["importance"],
    )
    buf = BytesIO()
    joblib.dump(model, buf)
    schema = [
        {
            "name": f,
            "type": "number" if f in numeric else "category",
            "example": xdev[f].dropna().iloc[0] if xdev[f].notna().any() else None,
        }
        for f in features
    ]
    report = {
        "task": task,
        "target": target,
        "features": features,
        "schema": schema,
        "winner": winner,
        "metric": metric,
        "leaderboard": board,
        "test": test,
        "importance": ranking,
        "classes": model.classes_ if cls else [],
        "trials": trials,
        "seed": seed,
        "folds": nfolds,
        "train_rows": len(ydev),
        "test_rows": len(ytest),
        "excluded": exclusions,
        "latency_ms": latency,
        "model_bytes": buf.tell(),
        "dropped_labels": len(df) - len(valid),
        "options": options,
    }
    return model, _clean(report)
