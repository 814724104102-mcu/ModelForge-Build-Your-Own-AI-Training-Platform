"""Optional CPU estimators with sklearn-native interfaces and lazy imports."""

from importlib import import_module

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

OPTIONAL = ("torch", "xgboost", "catboost", "lightgbm")


def candidate(name, classification, seed):
    import_module(name)
    estimator = (CPUClassifier if classification else CPURegressor)(
        name=name, seed=seed
    )
    return estimator, {
        "steps": [40, 80, 120],
        "rate": [0.02, 0.01, 0.005] if name == "torch" else [0.1, 0.05, 0.2],
    }


class _CPU(BaseEstimator):
    def __init__(self, name, seed, steps=40, rate=0.1):
        self.name = name
        self.seed = seed
        self.steps = steps
        self.rate = rate

    def fit(self, X, y):
        cls = isinstance(self, ClassifierMixin)
        self.n_features_in_ = X.shape[1]
        if cls:
            self.classes_, y = np.unique(y, return_inverse=True)
        if self.name == "torch":
            self._fit_torch(X, y, cls)
        else:
            module = import_module(self.name)
            opts = {
                "learning_rate": self.rate,
                "random_state": self.seed,
                "n_estimators": self.steps,
            }
            if self.name == "xgboost":
                estimator = module.XGBClassifier if cls else module.XGBRegressor
                opts.update(n_jobs=1, tree_method="hist", max_depth=4)
            elif self.name == "lightgbm":
                estimator = module.LGBMClassifier if cls else module.LGBMRegressor
                opts.update(n_jobs=1, verbosity=-1, min_child_samples=3)
            else:
                estimator = (
                    module.CatBoostClassifier if cls else module.CatBoostRegressor
                )
                opts.update(
                    thread_count=1, allow_writing_files=False, verbose=False, depth=4
                )
            self.model_ = estimator(**opts).fit(X, y)
        return self

    def _fit_torch(self, X, y, cls):
        import torch
        from torch import nn

        torch.set_num_threads(1)
        x = torch.as_tensor(X, dtype=torch.float32)
        if cls:
            target = torch.as_tensor(y, dtype=torch.long)
            loss_fn = nn.CrossEntropyLoss()
        else:
            self.mean_ = float(np.mean(y))
            self.scale_ = float(np.std(y)) or 1.0
            target = torch.as_tensor(
                (np.asarray(y) - self.mean_) / self.scale_, dtype=torch.float32
            ).reshape(-1, 1)
            loss_fn = nn.MSELoss()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            model = nn.Sequential(
                nn.Linear(x.shape[1], 32),
                nn.ReLU(),
                nn.Linear(32, len(self.classes_) if cls else 1),
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=self.rate)
            for _ in range(self.steps):
                optimizer.zero_grad()
                loss = loss_fn(model(x), target)
                loss.backward()
                optimizer.step()
            self.model_ = model.eval()

    def _output(self, X):
        if self.name == "torch":
            import torch

            with torch.no_grad():
                result = self.model_(torch.as_tensor(X, dtype=torch.float32))
                if hasattr(self, "classes_"):
                    return result.softmax(1).numpy()
                return result.numpy().ravel() * self.scale_ + self.mean_
        if hasattr(self, "classes_"):
            return self.model_.predict_proba(X)
        return self.model_.predict(X)


class CPUClassifier(ClassifierMixin, _CPU):
    def predict_proba(self, X):
        return self._output(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CPURegressor(RegressorMixin, _CPU):
    def predict(self, X):
        return self._output(X)
