from __future__ import annotations
import json
from pathlib import Path
import joblib
# Ensure custom estimator class is importable when unpickling the pipeline.
import estimators  # noqa: F401
import pandas as pd
import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "ckd_final_pipeline.joblib"
METADATA_PATH = Path(__file__).parent / "models" / "artifact_metadata.json"

def load_model_package():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    model = joblib.load(MODEL_PATH)
    if metadata.get("artifact_version") != "1.0.0":
        raise ValueError("Unsupported model artifact version.")
    if not hasattr(model, "predict_proba"):
        raise TypeError("Artifact does not expose predict_proba.")
    return model, metadata

def prepare_feature_frame(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    data = frame.copy()
    drop_cols = ["PatientID", "DoctorInCharge", "Diagnosis"]
    data = data.drop(columns=[c for c in drop_cols if c in data.columns], errors="ignore")
    expected = list(metadata["feature_columns"])
    missing = sorted(set(expected) - set(data.columns))
    if missing:
        raise ValueError("Missing required predictors: " + ", ".join(missing))
    return data.loc[:, expected].copy()

def predict_frame(frame: pd.DataFrame, model, metadata: dict) -> pd.DataFrame:
    features = prepare_feature_frame(frame, metadata)
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("Model artifact does not contain internal positive class 1=No-CKD.")
    p_no_ckd = probabilities[:, classes.index(1)]
    threshold = float(metadata["decision_threshold"])
    prediction = np.where(p_no_ckd >= threshold, "No-CKD", "CKD")
    result = pd.DataFrame({
        "Model_output_class": prediction,
        "No_CKD_model_score": p_no_ckd,
        "Decision_threshold": threshold,
    }, index=frame.index)
    result["Decision_explanation"] = [
        (
            f"CKD class assigned because No-CKD class score ({score:.1%}) "
            f"is below the cutoff ({threshold:.1%})."
            if label == "CKD" else
            f"No-CKD class assigned because No-CKD class score ({score:.1%}) "
            f"meets or exceeds the cutoff ({threshold:.1%})."
        )
        for label, score in zip(prediction, p_no_ckd)
    ]
    result["Clinical_CKD_probability"] = "Not available - not clinically validated"
    result["Interpretation"] = (
        "Research-demo classifier output only. No-CKD model score is not a person's "
        "chance of having CKD. Clinical probability is not available; do not use for "
        "diagnosis or medical decisions."
    )
    return result
