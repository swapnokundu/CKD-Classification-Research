from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from inference import load_model_package, predict_frame, prepare_feature_frame
from schema import (
    FEATURES, NUMERIC_COLS, CATEGORICAL_COLS, EXPECTED_SHA256,
    EXPECTED_ROWS, EXPECTED_COLUMNS,
)

ROOT = Path(__file__).parent
RESULTS = ROOT / "research_data"
st.set_page_config(page_title="NephroInsight AI", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.7rem;max-width:1420px}
.hero{padding:2.1rem 2.3rem;border-radius:22px;background:linear-gradient(115deg,#0b1c35,#123e58);color:#fff}
.hero h1{font-size:2.65rem;margin:0}
.hero p{color:#c8d9e8;font-size:1.05rem;margin:.45rem 0 0}
[data-testid="stMetric"]{background:#f4f8fc;padding:14px;border-radius:14px;border:1px solid #e4ebf3}
section[data-testid="stSidebar"]{border-right:1px solid #e8edf3}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model_package():
    return load_model_package()

def load_csv(name: str) -> pd.DataFrame:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def render_disclaimer():
    st.warning(
        "Academic research demonstration only. The source dataset is described by its uploader as synthetic and educational; "
        "its label-generation process is not independently verified. This platform is not a clinically validated diagnostic, "
        "screening, risk-prediction or treatment tool. Do not enter identifiable patient data or use outputs for medical decisions."
    )

def overview(model_meta):
    st.markdown(
        '<div class="hero"><h1>NephroInsight AI</h1>'
        '<p>Explainable CKD Classification Research Platform</p>'
        '<span>Research evidence · Transparent model outputs · Reproducible workflow</span></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Dataset records", "1,659")
    c2.metric("Source columns", "54")
    c3.metric("Eligible predictors", "51")
    c4.metric("Stage 6 candidates", "22")
    render_disclaimer()
    st.subheader("Platform status")
    if model_meta:
        st.success("Final research-demo model artifact loaded.")
        a,b,c = st.columns(3)
        a.metric("Selected candidate", model_meta.get("selected_family", "Unknown"))
        b.metric("Decision threshold", f"{float(model_meta.get('decision_threshold', 0.5)):.4f}")
        c.metric("Training rows", str(model_meta.get("training_rows", "—")))
        st.caption("Artifact model-selection quantities are not independent validation performance.")
    else:
        st.info("Research evidence pages are ready. Prediction becomes available after the verified training/export step creates a model package.")
    st.subheader("Research evidence")
    outer = load_csv("stage5_model_outer_cv_summary.csv")
    if not outer.empty:
        st.dataframe(outer, use_container_width=True, hide_index=True)
    else:
        st.caption("Stage 5 evidence CSV is not present.")

def dataset_page():
    st.header("Dataset Explorer")
    c1,c2,c3 = st.columns(3)
    c1.metric("Rows", f"{EXPECTED_ROWS:,}")
    c2.metric("Columns", EXPECTED_COLUMNS)
    c3.metric("Predictors", len(FEATURES))
    st.write("Audited dataset fingerprint")
    st.code(EXPECTED_SHA256)
    st.caption("PatientID and DoctorInCharge are excluded from model predictors.")
    st.dataframe(pd.DataFrame([
        {"Original Diagnosis code": 0, "Class": "No-CKD", "Records": 135, "Share": "8.14%"},
        {"Original Diagnosis code": 1, "Class": "CKD", "Records": 1524, "Share": "91.86%"},
    ]), use_container_width=True, hide_index=True)
    st.write(f"Predictors: {len(NUMERIC_COLS)} numeric and {len(CATEGORICAL_COLS)} categorical.")
    upload = st.file_uploader("Validate a local copy of the audited source CSV", type=["csv"], key="dataset_validation")
    if upload:
        raw = upload.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        df = pd.read_csv(upload)
        st.write("Observed dimensions:", df.shape)
        st.write("Observed SHA-256:")
        st.code(digest)
        if digest == EXPECTED_SHA256 and df.shape == (EXPECTED_ROWS, EXPECTED_COLUMNS):
            st.success("Exact checksum and dimensions match the audited primary dataset.")
        else:
            st.error("This file does not match the audited source and will not be used for prediction.")

def benchmark_page():
    st.header("Stage 5 — Fresh Nested-CV Benchmark")
    st.caption("Fifteen classifier families; five outer folds and three inner folds. Results are research evaluation evidence, not the final app artifact.")
    outer = load_csv("stage5_model_outer_cv_summary.csv")
    if outer.empty:
        st.info("Stage 5 results are not available.")
        return
    st.dataframe(outer, use_container_width=True, hide_index=True)
    if "average_precision_NoCKD_mean" in outer.columns:
        st.bar_chart(outer.set_index("model")[["average_precision_NoCKD_mean"]])
    rf = outer.loc[outer["model"] == "Random Forest"]
    if not rf.empty:
        recall = float(rf.iloc[0]["NoCKD_recall_mean"])
        st.info(f"Random Forest's mean No-CKD recall at the reported fixed operating point is {recall:.3f}; high average precision must not be mistaken for high recall.")

def threshold_page():
    st.header("Stage 6 — Threshold and Operating-Point Analysis")
    st.caption("The inner-selected 22-candidate procedure is separate from the Stage 5 classifier-family benchmark.")
    df = load_csv("stage6_selected_procedure_mean_sd.csv")
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Stage 6 mean/SD results are not available.")
    st.markdown("### Fixed 0.50 vs inner-tuned threshold")
    decision = load_csv("stage6_selected_procedure_pooled_decision_metrics.csv")
    if not decision.empty:
        st.dataframe(decision, use_container_width=True)
    st.caption("Thresholds were selected from inner out-of-fold predictions within each outer training fold, not from outer-test labels.")

def explainability_page():
    st.header("Stage 8 — Explainability Evidence")
    st.write("Saved cross-fitted SHAP global grouped importance for Full-XGBoost and Boruta-XGBoost.")
    shap = load_csv("shap_global_grouped_importance.csv")
    if shap.empty:
        st.info("SHAP evidence CSV is not available.")
        return
    model_name = st.selectbox("Explanation analysis", sorted(shap["model"].unique()))
    view = shap[shap["model"] == model_name].sort_values("mean_abs_grouped_shap", ascending=False)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.bar_chart(view.set_index("feature")[["mean_abs_grouped_shap"]])
    st.caption("SHAP values are on the model raw-margin scale and are not causal effects. The global summary is not a local explanation for a new record.")

def prediction_page(model, metadata):
    st.header("Prediction Sandbox")
    if model is None or metadata is None:
        st.error("Prediction is locked: no trained model package was found.")
        st.markdown("""
        From the repository root, run the training/export script with the exact audited CSV:

        ```bash
        python product/train_export_model.py --csv "/path/to/Chronic_Kidney_Dsease_data.csv"
        ```

        It verifies the SHA-256 and dimensions, selects a final demo candidate from the 22 Stage 6 procedures using 3-fold OOF predictions, selects the threshold from those OOF predictions, and exports the fitted preprocessing-plus-model pipeline.
        """)
        return

    tab1,tab2 = st.tabs(["Single-record input", "CSV batch prediction"])
    with tab1:
        st.caption("Inputs default to dataset medians/modes. Change values only for a research demonstration.")
        vals = {}
        with st.form("single_prediction"):
            st.subheader("Numeric predictors")
            cols = st.columns(3)
            for idx, col in enumerate(NUMERIC_COLS):
                default = float(metadata["numeric_defaults"][col])
                bounds = metadata["numeric_ranges"][col]
                with cols[idx % 3]:
                    vals[col] = st.number_input(
                        col, value=default, min_value=float(bounds["min"]),
                        max_value=float(bounds["max"]), format="%.5f",
                        key=f"num_{col}"
                    )
            st.subheader("Categorical predictors")
            cols = st.columns(3)
            for idx, col in enumerate(CATEGORICAL_COLS):
                options = metadata["categorical_options"][col]
                default = metadata["numeric_defaults"][col]
                with cols[idx % 3]:
                    vals[col] = st.selectbox(
                        col, options=options,
                        index=options.index(default) if default in options else 0,
                        key=f"cat_{col}"
                    )
            submit = st.form_submit_button("Run research-demo model")
        if submit:
            row = pd.DataFrame([{c: vals[c] for c in FEATURES}])
            output = predict_frame(row, model, metadata)
            p = float(output.iloc[0]["No_CKD_model_score"])
            x,y = st.columns(2)
            x.metric("Model output class", output.iloc[0]["Model_output_class"])
            y.metric("No-CKD model score", f"{p:.1%}")
            st.caption(f"Decision threshold: {float(metadata['decision_threshold']):.4f}")
            st.info("This is a classifier output on an uploader-described synthetic dataset. It is not a clinical probability or diagnosis.")
            st.download_button("Download output CSV", output.to_csv(index=False).encode("utf-8"), "nephroinsight_single_output.csv", "text/csv")

    with tab2:
        st.write("Upload a CSV containing all 51 predictor columns. Optional PatientID, DoctorInCharge and Diagnosis columns are ignored.")
        batch = st.file_uploader("Upload prediction CSV", type=["csv"], key="batch_prediction")
        if batch:
            df = pd.read_csv(batch)
            try:
                features = prepare_feature_frame(df, metadata)
                st.write(f"Ready to process {len(features):,} records.")
                if st.button("Run batch prediction"):
                    result = predict_frame(df, model, metadata)
                    combined = pd.concat([df.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
                    st.dataframe(combined.head(100), use_container_width=True)
                    st.download_button(
                        "Download batch results", combined.to_csv(index=False).encode("utf-8"),
                        "nephroinsight_batch_predictions.csv", "text/csv"
                    )
            except Exception as exc:
                st.error(str(exc))

def main():
    try:
        model, metadata = get_model_package()
    except Exception as exc:
        model, metadata = None, None
        st.error(f"Model package could not be loaded: {exc}")
    with st.sidebar:
        st.title("🩺 NephroInsight AI")
        st.caption("CKD Research Platform")
        page = st.radio("Navigation", [
            "Overview", "Dataset Explorer", "Stage 5 Benchmark",
            "Stage 6 Threshold Analysis", "Stage 8 Explainability",
            "Prediction Sandbox"
        ])
        st.divider()
        st.caption("Academic demonstration only")
    if page == "Overview":
        overview(metadata)
    elif page == "Dataset Explorer":
        dataset_page()
    elif page == "Stage 5 Benchmark":
        benchmark_page()
    elif page == "Stage 6 Threshold Analysis":
        threshold_page()
    elif page == "Stage 8 Explainability":
        explainability_page()
    else:
        prediction_page(model, metadata)
    st.divider()
    st.caption("NephroInsight AI · Research demonstration · No clinical validation")

if __name__ == "__main__":
    main()
