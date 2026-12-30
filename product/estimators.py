from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier


class FoldLocalScalePosWeightXGBClassifier(ClassifierMixin, BaseEstimator):
    """Compute XGBoost class weight using only labels passed to this fit call.

    Internal label 1 is No-CKD (minority) and label 0 is CKD (majority).
    """
    def __init__(
        self, n_estimators=120, learning_rate=0.05, max_depth=3,
        subsample=0.9, colsample_bytree=0.9, min_child_weight=2,
        reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", n_jobs=1, random_state=42
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.eval_metric = eval_metric
        self.tree_method = tree_method
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        y_array = np.asarray(y, dtype=int).ravel()
        labels, counts = np.unique(y_array, return_counts=True)
        count_map = {int(label): int(count) for label, count in zip(labels, counts)}
        if set(count_map) != {0, 1}:
            raise ValueError("Both CKD (0) and No-CKD (1) classes are required.")
        self.fit_class_counts_ = count_map
        self.scale_pos_weight_ = count_map[0] / count_map[1]
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            max_depth=self.max_depth, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight, reg_lambda=self.reg_lambda,
            scale_pos_weight=self.scale_pos_weight_, objective=self.objective,
            eval_metric=self.eval_metric, tree_method=self.tree_method,
            n_jobs=self.n_jobs, random_state=self.random_state,
        )
        self.model_.fit(X, y_array)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict_proba(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("Estimator has not been fitted.")
        return self.model_.predict_proba(X)

    def predict(self, X):
        if not hasattr(self, "model_"):
            raise RuntimeError("Estimator has not been fitted.")
        return self.model_.predict(X)
