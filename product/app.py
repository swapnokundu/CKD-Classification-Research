from __future__ import annotations

import hashlib
from html import escape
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
:root { color-scheme: light; }
[data-testid="stAppViewContainer"] {
    background: linear-gradient(180deg, #f5f8fc 0%, #edf3f8 100%);
    color: #14283f;
}
[data-testid="stHeader"] {
    background: rgba(245, 248, 252, 0.92);
}
.block-container {
    padding: 2rem 2rem 3rem;
    max-width: 1480px;
}
.hero {
    position: relative;
    overflow: hidden;
    padding: 2.4rem 2.6rem;
    border-radius: 26px;
    background: linear-gradient(118deg, #0a1e37 0%, #10415b 58%, #0e746f 100%);
    color: #ffffff;
    box-shadow: 0 16px 38px rgba(13, 43, 66, 0.18);
}
.hero h1 {
    color: #ffffff !important;
    font-size: clamp(2.1rem, 4vw, 3rem);
    letter-spacing: -0.035em;
    font-weight: 800;
    margin: 0;
}
.hero p {
    color: #d5e7f4 !important;
    font-size: 1.08rem;
    margin: .6rem 0 .35rem;
}
.hero span {
    display: inline-block;
    color: #c0e8e3;
    font-size: .94rem;
    margin-top: .25rem;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b2038 0%, #123b53 100%);
    border-right: 1px solid rgba(255,255,255,.08);
}
section[data-testid="stSidebar"] > div {
    background: transparent;
}
section[data-testid="stSidebar"] * {
    color: #eaf3fb;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    border-radius: 10px;
}
[data-testid="stMetric"] {
    background: #ffffff !important;
    color: #14283f !important;
    padding: 1.05rem 1.1rem;
    border-radius: 18px;
    border: 1px solid #e2eaf2;
    box-shadow: 0 7px 22px rgba(24, 54, 82, 0.07);
    min-height: 112px;
}
[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricLabel"],
[data-testid="stMetric"] [data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #14283f !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-weight: 750;
    letter-spacing: -0.025em;
}
main h1, main h2, main h3, main h4 {
    color: #122b45 !important;
    letter-spacing: -0.02em;
}
main p, main li, main label, main .stMarkdown {
    color: #253c53;
}
div[data-testid="stAlert"] {
    background: #eaf2f9 !important;
    border: 1px solid #c7d9e8 !important;
    border-left: 5px solid #2c718f !important;
    border-radius: 14px !important;
}
div[data-testid="stAlert"] *,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"],
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stAlert"] p {
    color: #18344d !important;
    opacity: 1 !important;
}
div[data-testid="stAlert"] svg {
    opacity: 1 !important;
    color: #2c718f !important;
}
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] *,
[data-testid="stWidgetLabel"] p,
.stNumberInput label, .stSelectbox label,
.stTextInput label, .stMultiSelect label,
.stSlider label, .stDateInput label {
    color: #203b54 !important;
    opacity: 1 !important;
}
[data-baseweb="input"] input,
[data-baseweb="select"] *,
[data-testid="stNumberInput"] input {
    color: #172f46 !important;
    -webkit-text-fill-color: #172f46 !important;
}
.stButton > button,
.stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: #105c68 !important;
    border: 1px solid #105c68 !important;
    color: #ffffff !important;
}
.stButton > button *,
.stDownloadButton > button *,
[data-testid="stFormSubmitButton"] > button * {
    color: #ffffff !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: #0b4854 !important;
    border-color: #0b4854 !important;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid #e2eaf2;
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 5px 18px rgba(24, 54, 82, .05);
}
[data-testid="stTabs"] [role="tab"] {
    border-radius: 10px 10px 0 0;
    font-weight: 650;
}
[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #e2eaf2;
    border-radius: 18px;
    padding: 1.2rem 1.25rem;
    box-shadow: 0 7px 22px rgba(24, 54, 82, .05);
}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius: 12px;
    font-weight: 650;
    padding: .55rem 1.05rem;
    transition: transform .15s ease, box-shadow .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 7px 18px rgba(16, 65, 91, .16);
}
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    background: #ffffff;
    border-radius: 10px;
}
hr {
    border-color: #dce6ef;
}
.field-label {
    color: #18344d !important;
    font-size: .92rem;
    font-weight: 700;
    line-height: 1.35;
    min-height: 1.35rem;
    margin: .2rem 0 .4rem;
}
[data-testid="stWidgetLabel"] {
    display: flex !important;
    visibility: visible !important;
    margin-bottom: .35rem !important;
    color: #18344d !important;
    opacity: 1 !important;
}
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] span,
[data-testid="stWidgetLabel"] div,
[data-testid="stWidgetLabel"] * {
    color: #18344d !important;
    -webkit-text-fill-color: #18344d !important;
    opacity: 1 !important;
    font-weight: 700 !important;
    font-size: .92rem !important;
}
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] input[type="number"],
[data-baseweb="input"] input,
[data-baseweb="select"] input,
[data-baseweb="select"] [role="combobox"],
input[type="number"],
input[type="text"],
textarea {
    color: #102a43 !important;
    -webkit-text-fill-color: #102a43 !important;
    background-color: #ffffff !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
[data-testid="stNumberInput"] button {
    color: #ffffff !important;
    opacity: 1 !important;
}
input::placeholder,
textarea::placeholder {
    color: #64788b !important;
    -webkit-text-fill-color: #64788b !important;
    opacity: 1 !important;
}
main [data-testid="stNumberInput"] button {
    color: #ffffff !important;
}
.nia-notice {
    display: block;
    padding: 1rem 1.15rem;
    margin: .65rem 0 1rem;
    border: 1px solid;
    border-left-width: 5px;
    border-radius: 14px;
    color: #18344d !important;
    font-size: .96rem;
    line-height: 1.6;
    font-weight: 550;
}
.nia-notice * {
    color: #18344d !important;
    opacity: 1 !important;
}
.nia-notice.warning {
    background: #fff7df;
    border-color: #e8c96f;
    border-left-color: #b7791f;
}
.nia-notice.success {
    background: #e8f6ed;
    border-color: #abd9bb;
    border-left-color: #23834b;
}
.nia-notice.info {
    background: #eaf3fb;
    border-color: #bfd6e8;
    border-left-color: #2c718f;
}
.nia-notice.error {
    background: #fff0f0;
    border-color: #edc1c1;
    border-left-color: #bd3434;
}
button[kind="primary"],
[data-testid="stFormSubmitButton"] button,
[data-testid="stDownloadButton"] button {
    background: #105c68 !important;
    border-color: #105c68 !important;
    color: #ffffff !important;
}
button[kind="primary"] *,
[data-testid="stFormSubmitButton"] button *,
[data-testid="stDownloadButton"] button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

@media (max-width: 760px) {
    .block-container { padding: 1rem .9rem 2rem; }
    .hero { padding: 1.6rem 1.35rem; border-radius: 20px; }
    .hero h1 { font-size: 2rem; }
    [data-testid="stMetric"] { min-height: 96px; }
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model_package():
    return load_model_package()

def load_csv(name: str) -> pd.DataFrame:
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

def render_notice(message: str, kind: str = "info") -> None:
    safe_message = escape(str(message))
    safe_kind = kind if kind in {"warning", "success", "info", "error"} else "info"
    st.markdown(
        f'<div class="nia-notice {safe_kind}" role="status">{safe_message}</div>',
        unsafe_allow_html=True,
    )

def render_disclaimer():
    render_notice(
        "Academic research demonstration only. The source dataset is described by its uploader as synthetic and educational; "
        "its label-generation process is not independently verified. This platform is not a clinically validated diagnostic, "
        "screening, risk-prediction or treatment tool. Do not enter identifiable patient data or use outputs for medical decisions.",
        "warning",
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
        render_notice("Final research-demo model artifact loaded.", "success")
        a,b,c = st.columns(3)
        a.metric("Selected candidate", model_meta.get("selected_family", "Unknown"))
        b.metric("Decision threshold", f"{float(model_meta.get('decision_threshold', 0.5)):.4f}")
        c.metric("Training rows", str(model_meta.get("training_rows", "—")))
        st.caption("Artifact model-selection quantities are not independent validation performance.")
    else:
        render_notice("Research evidence pages are ready. Prediction becomes available after the verified training/export step creates a model package.", "info")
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
            render_notice("Exact checksum and dimensions match the audited primary dataset.", "success")
        else:
            render_notice("This file does not match the audited source and will not be used for prediction.", "error")

def benchmark_page():
    st.header("Stage 5 — Fresh Nested-CV Benchmark")
    st.caption("Fifteen classifier families; five outer folds and three inner folds. Results are research evaluation evidence, not the final app artifact.")
    outer = load_csv("stage5_model_outer_cv_summary.csv")
    if outer.empty:
        render_notice("Stage 5 results are not available.", "info")
        return
    st.dataframe(outer, use_container_width=True, hide_index=True)
    if "average_precision_NoCKD_mean" in outer.columns:
        st.bar_chart(outer.set_index("model")[["average_precision_NoCKD_mean"]])
    rf = outer.loc[outer["model"] == "Random Forest"]
    if not rf.empty:
        recall = float(rf.iloc[0]["NoCKD_recall_mean"])
        render_notice(f"Random Forest's mean No-CKD recall at the reported fixed operating point is {recall:.3f}; high average precision must not be mistaken for high recall.", "info")

def threshold_page():
    st.header("Stage 6 — Threshold and Operating-Point Analysis")
    st.caption("The inner-selected 22-candidate procedure is separate from the Stage 5 classifier-family benchmark.")
    df = load_csv("stage6_selected_procedure_mean_sd.csv")
    if not df.empty:
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        render_notice("Stage 6 mean/SD results are not available.", "info")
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
        render_notice("SHAP evidence CSV is not available.", "info")
        return
    model_name = st.selectbox("Explanation analysis", sorted(shap["model"].unique()))
    view = shap[shap["model"] == model_name].sort_values("mean_abs_grouped_shap", ascending=False)
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.bar_chart(view.set_index("feature")[["mean_abs_grouped_shap"]])
    st.caption("SHAP values are on the model raw-margin scale and are not causal effects. The global summary is not a local explanation for a new record.")

def prediction_page(model, metadata):
    st.header("Prediction Sandbox")
    if model is None or metadata is None:
        render_notice("Prediction is locked: no trained model package was found.", "error")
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
                    st.markdown(
                        f'<div style="display:block!important;visibility:visible!important;'
                        f'color:#102a43!important;-webkit-text-fill-color:#102a43!important;'
                        f'font-size:15px;font-weight:800;line-height:1.4;'
                        f'background:#e8f1f8;padding:7px 10px;border-radius:8px;'
                        f'margin:2px 0 7px 0;">{escape(col)}</div>',
                        unsafe_allow_html=True,
                    )
                    vals[col] = st.number_input(
                        col, value=default, min_value=float(bounds["min"]),
                        max_value=float(bounds["max"]), format="%.5f",
                        key=f"num_{col}", label_visibility="collapsed"
                    )
            st.subheader("Categorical predictors")
            cols = st.columns(3)
            for idx, col in enumerate(CATEGORICAL_COLS):
                options = metadata["categorical_options"][col]
                default = metadata["numeric_defaults"][col]
                with cols[idx % 3]:
                    st.markdown(
                        f'<div style="display:block!important;visibility:visible!important;'
                        f'color:#102a43!important;-webkit-text-fill-color:#102a43!important;'
                        f'font-size:15px;font-weight:800;line-height:1.4;'
                        f'background:#e8f1f8;padding:7px 10px;border-radius:8px;'
                        f'margin:2px 0 7px 0;">{escape(col)}</div>',
                        unsafe_allow_html=True,
                    )
                    vals[col] = st.selectbox(
                        col, options=options,
                        index=options.index(default) if default in options else 0,
                        key=f"cat_{col}", label_visibility="collapsed"
                    )
            submit = st.form_submit_button("Run research-demo model", type="primary")
        if submit:
            row = pd.DataFrame([{c: vals[c] for c in FEATURES}])
            output = predict_frame(row, model, metadata)
            p = float(output.iloc[0]["No_CKD_model_score"])
            threshold = float(metadata["decision_threshold"])
            assigned_class = str(output.iloc[0]["Model_output_class"])
            x,y = st.columns(2)
            x.metric("Model-selected class", assigned_class)
            y.metric("Clinical CKD risk", "Not available")
            st.caption(
                f"Technical model output only — No-CKD class score: {p:.1%} "
                f"· No-CKD decision cutoff: {threshold:.1%}. "
                "The score is not a person's chance of having or avoiding CKD."
            )
            if assigned_class == "CKD":
                reason = (
                    f"The model assigned the CKD class because its No-CKD class score "
                    f"({p:.1%}) was below the No-CKD cutoff ({threshold:.1%})."
                )
            else:
                reason = (
                    f"The model assigned the No-CKD class because its No-CKD class score "
                    f"({p:.1%}) met or exceeded the cutoff ({threshold:.1%})."
                )
            render_notice(reason, "info")
            render_notice(
                "Important: the No-CKD class score is not a person's chance of having CKD. "
                "This research demonstration uses a dataset described by its uploader as synthetic and educational, "
                "has no independent clinical validation, and must not be used for diagnosis or medical decisions.",
                "warning",
            )
            st.download_button("Download output CSV", output.to_csv(index=False).encode("utf-8"), "nephroinsight_single_output.csv", "text/csv", type="primary")

    with tab2:
        st.write("Upload a CSV containing all 51 predictor columns. Optional PatientID, DoctorInCharge and Diagnosis columns are ignored.")
        batch = st.file_uploader("Upload prediction CSV", type=["csv"], key="batch_prediction")
        if batch:
            df = pd.read_csv(batch)
            try:
                features = prepare_feature_frame(df, metadata)
                st.write(f"Ready to process {len(features):,} records.")
                if st.button("Run batch prediction", type="primary"):
                    result = predict_frame(df, model, metadata)
                    combined = pd.concat([df.reset_index(drop=True), result.reset_index(drop=True)], axis=1)
                    st.dataframe(combined.head(100), use_container_width=True)
                    st.download_button(
                        "Download batch results", combined.to_csv(index=False).encode("utf-8"),
                        "nephroinsight_batch_predictions.csv", "text/csv"
                    )
            except Exception as exc:
                render_notice(str(exc), "error")

def main():
    try:
        model, metadata = get_model_package()
    except Exception as exc:
        model, metadata = None, None
        render_notice(f"Model package could not be loaded: {exc}", "error")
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
