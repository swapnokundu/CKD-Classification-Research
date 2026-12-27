from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from schema import (
    CATEGORICAL_COLS, NUMERIC_COLS, FEATURES, EXCLUDED_COLUMNS,
    TARGET_COLUMN, EXPECTED_ROWS, EXPECTED_COLUMNS, EXPECTED_SHA256,
)

SEED = 42
INTERNAL_POSITIVE_LABEL = 1  # 1 = No-CKD; original Diagnosis=0


class FoldLocalScalePosWeightXGBClassifier(ClassifierMixin, BaseEstimator):
    """Stage 6 wrapper: compute scale_pos_weight from this fit's labels only."""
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


def standard_preprocessor():
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", ohe),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_COLS), ("cat", categorical, CATEGORICAL_COLS)],
        remainder="drop", sparse_threshold=0.0,
    )


def smotenc_preprocessors():
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    pre = ColumnTransformer(
        [("num", numeric, NUMERIC_COLS), ("cat", categorical, CATEGORICAL_COLS)],
        remainder="drop", sparse_threshold=0.0,
    )
    n_num, n_cat = len(NUMERIC_COLS), len(CATEGORICAL_COLS)
    cat_indices = list(range(n_num, n_num + n_cat))
    post = ColumnTransformer(
        [("num", "passthrough", list(range(n_num))), ("cat", ohe, cat_indices)],
        remainder="drop", sparse_threshold=0.0,
    )
    return pre, cat_indices, post


def base_estimators():
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, solver="liblinear", max_iter=4000, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, max_features="sqrt", min_samples_leaf=1,
            class_weight=None, n_jobs=1, random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=3, subsample=0.9,
            colsample_bytree=0.9, min_child_weight=2, reg_lambda=1.0,
            scale_pos_weight=1.0, objective="binary:logistic",
            eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=SEED
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=15,
            class_weight=None, verbosity=-1, n_jobs=1, random_state=SEED
        ),
    }


def weighted_estimators():
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, solver="liblinear", max_iter=4000,
            class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, max_features="sqrt", min_samples_leaf=1,
            class_weight="balanced_subsample", n_jobs=1, random_state=SEED
        ),
        "XGBoost": FoldLocalScalePosWeightXGBClassifier(
            n_estimators=120, learning_rate=0.05, max_depth=3, subsample=0.9,
            colsample_bytree=0.9, min_child_weight=2, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", n_jobs=1, random_state=SEED
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=120, learning_rate=0.05, num_leaves=15,
            class_weight="balanced", verbosity=-1, n_jobs=1, random_state=SEED
        ),
    }


def candidate_specs():
    specs = []
    for family, estimator in base_estimators().items():
        for strategy, label in [
            ("none", "No resampling"), ("ros", "RandomOverSampler"),
            ("rus", "RandomUnderSampler"), ("smotenc", "SMOTENC")
        ]:
            specs.append({
                "candidate": f"{family} | {label}",
                "family": family, "strategy": strategy, "estimator": estimator
            })
    for family, estimator in weighted_estimators().items():
        specs.append({
            "candidate": f"{family} | Class-weighted",
            "family": family, "strategy": "weighted", "estimator": estimator
        })
    specs.extend([
        {
            "candidate": "Balanced Random Forest | Native",
            "family": "Balanced Random Forest", "strategy": "native",
            "estimator": BalancedRandomForestClassifier(
                n_estimators=120, replacement=True, sampling_strategy="all",
                n_jobs=1, random_state=SEED
            )
        },
        {
            "candidate": "EasyEnsemble | Native",
            "family": "EasyEnsemble", "strategy": "native",
            "estimator": EasyEnsembleClassifier(
                n_estimators=10, n_jobs=1, random_state=SEED
            )
        },
    ])
    if len(specs) != 22:
        raise RuntimeError(f"Expected 22 Stage 6 candidates, found {len(specs)}.")
    return specs


def build_pipeline(spec):
    estimator = clone(spec["estimator"])
    strategy = spec["strategy"]
    if strategy == "smotenc":
        pre, cat_indices, post = smotenc_preprocessors()
        sampler = SMOTENC(
            categorical_features=cat_indices, sampling_strategy="auto",
            k_neighbors=5, random_state=SEED
        )
        return ImbPipeline([
            ("preprocess_ordinal", pre), ("sampler", sampler),
            ("encode_after_smote", post), ("model", estimator)
        ])
    sampler = {
        "ros": RandomOverSampler(random_state=SEED),
        "rus": RandomUnderSampler(random_state=SEED),
        "none": "passthrough", "weighted": "passthrough", "native": "passthrough",
    }[strategy]
    return ImbPipeline([
        ("preprocess", standard_preprocessor()),
        ("sampler", sampler), ("model", estimator)
    ])


def youden_threshold(y_true, p_positive):
    fpr, tpr, thresholds = roc_curve(y_true, p_positive, drop_intermediate=False)
    thresholds = np.asarray(thresholds, dtype=float)
    valid = np.isfinite(thresholds)
    if not valid.any():
        return 0.5
    j_stat = tpr - fpr
    best_j = np.max(j_stat[valid])
    candidates = np.flatnonzero(valid & np.isclose(j_stat, best_j))
    chosen = candidates[np.argmin(np.abs(thresholds[candidates] - 0.5))]
    return float(thresholds[chosen])


def check_dataset(csv_path: Path):
    raw = csv_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(
            "CSV SHA-256 mismatch. Only the exact audited primary dataset is accepted. "
            f"Expected {EXPECTED_SHA256}; got {sha}."
        )
    df = pd.read_csv(csv_path)
    if df.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise ValueError(f"Expected {(EXPECTED_ROWS, EXPECTED_COLUMNS)}, got {df.shape}.")
    required = set(FEATURES + EXCLUDED_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")
    if df.duplicated().any() or df["PatientID"].duplicated().any():
        raise ValueError("Duplicate records or PatientID values detected.")
    if df[TARGET_COLUMN].isna().any() or set(df[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Diagnosis must contain exactly original labels 0 and 1.")
    X = df[FEATURES].copy()
    y = (df[TARGET_COLUMN].astype(int) == 0).astype(int)  # positive = No-CKD
    if y.value_counts().to_dict() != {0: 1524, 1: 135}:
        raise ValueError("Class counts do not match the audited class distribution.")
    return df, X, y, sha


def main():
    parser = argparse.ArgumentParser(
        description="Select and export a research-demo CKD model using the Stage 6 candidate procedure."
    )
    parser.add_argument("--csv", required=True, help="Path to the original audited 1,659 × 54 CSV.")
    parser.add_argument("--output-dir", default="product/models", help="Output directory for the model package.")
    args = parser.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Checking source dataset fingerprint and schema...")
    df, X, y, dataset_sha = check_dataset(csv_path)
    print(f"Verified: {df.shape[0]} records × {df.shape[1]} columns; No-CKD positive n={int(y.sum())}.")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + 1001)
    rows = []
    best = None

    print("Selecting one final demo estimator from 22 Stage 6 candidates using 3-fold OOF AP...")
    print("This is model selection for the demo artifact, NOT an independent performance evaluation.")
    for idx, spec in enumerate(candidate_specs(), start=1):
        pipe = build_pipeline(spec)
        proba_all = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)
        class_pos = list(pipe_classes := np.array([0, 1])).index(INTERNAL_POSITIVE_LABEL)
        p = proba_all[:, class_pos]
        ap = float(average_precision_score(y, p))
        threshold = youden_threshold(y, p)
        pred = (p >= threshold).astype(int)
        ba = float(balanced_accuracy_score(y, pred))
        row = {
            "candidate": spec["candidate"], "family": spec["family"],
            "strategy": spec["strategy"], "oof_average_precision_NoCKD": ap,
            "oof_selected_threshold": threshold, "oof_balanced_accuracy": ba,
        }
        rows.append(row)
        print(f"[{idx:02d}/22] {spec['candidate']}: AP={ap:.4f}, threshold={threshold:.4f}, BA={ba:.4f}")
        key = (ap, ba)
        if best is None or key > best["key"]:
            best = {"key": key, "spec": spec, "threshold": threshold, "ap": ap, "ba": ba}

    selection = pd.DataFrame(rows).sort_values(
        ["oof_average_precision_NoCKD", "oof_balanced_accuracy"], ascending=False
    )
    selection.to_csv(out_dir / "final_artifact_candidate_selection.csv", index=False)

    print(f"Selected for final demo artifact: {best['spec']['candidate']}")
    final_pipeline = build_pipeline(best["spec"])
    final_pipeline.fit(X, y)

    defaults = {}
    ranges = {}
    for col in NUMERIC_COLS:
        values = pd.to_numeric(X[col], errors="coerce")
        defaults[col] = float(values.median())
        ranges[col] = {"min": float(values.min()), "max": float(values.max())}
    categorical_options = {}
    for col in CATEGORICAL_COLS:
        vals = sorted(pd.to_numeric(X[col], errors="coerce").dropna().unique().tolist())
        categorical_options[col] = [int(v) if float(v).is_integer() else float(v) for v in vals]
        mode = X[col].mode(dropna=True)
        defaults[col] = int(mode.iloc[0]) if not mode.empty else 0

    artifact_path = out_dir / "ckd_final_pipeline.joblib"
    joblib.dump(final_pipeline, artifact_path, compress=3)

    metadata = {
        "product_name": "NephroInsight AI",
        "artifact_version": "1.0.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha,
        "dataset_shape": [int(df.shape[0]), int(df.shape[1])],
        "feature_columns": FEATURES,
        "numeric_columns": NUMERIC_COLS,
        "categorical_columns": CATEGORICAL_COLS,
        "excluded_columns": EXCLUDED_COLUMNS,
        "target_column": TARGET_COLUMN,
        "original_target_mapping": {"0": "No-CKD", "1": "CKD"},
        "internal_target_mapping": {"0": "CKD", "1": "No-CKD"},
        "positive_class": "No-CKD",
        "positive_class_internal_code": INTERNAL_POSITIVE_LABEL,
        "selected_candidate": best["spec"]["candidate"],
        "selected_family": best["spec"]["family"],
        "selected_imbalance_strategy": best["spec"]["strategy"],
        "oof_model_selection_average_precision_NoCKD": best["ap"],
        "oof_model_selection_balanced_accuracy_at_selected_threshold": best["ba"],
        "decision_threshold": best["threshold"],
        "threshold_method": "Youden J on 3-fold out-of-fold probabilities",
        "selection_method": "Highest 3-fold OOF No-CKD Average Precision; tie-break on balanced accuracy",
        "selection_warning": "These OOF metrics are used for final artifact selection only. They are not an unbiased performance estimate and must not be reported as validation results.",
        "training_rows": int(len(X)),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "class_counts_internal": {"CKD_0": int((y == 0).sum()), "No_CKD_1": int((y == 1).sum())},
        "numeric_defaults": defaults,
        "numeric_ranges": ranges,
        "categorical_options": categorical_options,
    }
    (out_dir / "artifact_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model: {artifact_path}")
    print(f"Saved metadata: {out_dir / 'artifact_metadata.json'}")
    print("Important: the artifact is an educational research demo, not a clinically validated model.")


if __name__ == "__main__":
    main()
