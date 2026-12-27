import streamlit as st
import pandas as pd
import numpy as np
import json, hashlib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="NephroInsight AI", page_icon="🩺", layout="wide")

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "research_data"
MODEL_DIR = ROOT / "models"
EXPECTED_SHA = "e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746"
CATEGORICAL = [
    "Gender", "Ethnicity", "SocioeconomicStatus", "EducationLevel", "Smoking",
    "FamilyHistoryKidneyDisease", "FamilyHistoryHypertension",
    "FamilyHistoryDiabetes", "PreviousAcuteKidneyInjury",
    "UrinaryTractInfections", "ACEInhibitors", "Diuretics", "Statins",
    "AntidiabeticMedications", "Edema", "HeavyMetalsExposure",
    "OccupationalExposureChemicals", "WaterQuality"
]
NUMERIC = [
    "Age", "BMI", "AlcoholConsumption", "PhysicalActivity", "DietQuality",
    "SleepQuality", "SystolicBP", "DiastolicBP", "FastingBloodSugar", "HbA1c",
    "SerumCreatinine", "BUNLevels", "GFR", "ProteinInUrine", "ACR",
    "SerumElectrolytesSodium", "SerumElectrolytesPotassium",
    "SerumElectrolytesCalcium", "SerumElectrolytesPhosphorus", "HemoglobinLevels",
    "CholesterolTotal", "CholesterolLDL", "CholesterolHDL",
    "CholesterolTriglycerides", "NSAIDsUse", "FatigueLevels", "NauseaVomiting",
    "MuscleCramps", "Itching", "QualityOfLifeScore", "MedicalCheckupsFrequency",
    "MedicationAdherence", "HealthLiteracy"
]
FEATURES = NUMERIC + CATEGORICAL
EXCLUDED = ["PatientID", "DoctorInCharge"]

st.markdown("""
<style>
.block-container{padding-top:2rem;max-width:1400px}
.hero{padding:2.2rem 2.3rem;border-radius:22px;background:linear-gradient(115deg,#0b1c35,#123e58);color:#fff}
.hero h1{font-size:2.6rem;margin:0}
.hero p{color:#c8d9e8;font-size:1.05rem}
.small-note{color:#63748b;font-size:.86rem}
[data-testid="stMetric"]{background:#f5f8fc;padding:15px;border-radius:14px;border:1px solid #e4ebf3}
</style>
""", unsafe_allow_html=True)

def read_csv_safe(path):
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()

def load_research():
    return {
        "outer": read_csv_safe(RESULTS / "stage5_model_outer_cv_summary.csv"),
        "pooled": read_csv_safe(RESULTS / "stage5_model_pooled_oof_summary.csv"),
        "threshold": read_csv_safe(RESULTS / "stage6_selected_procedure_mean_sd.csv"),
        "shap": read_csv_safe(RESULTS / "shap_global_grouped_importance.csv"),
    }

def artifact_status():
    files = list(MODEL_DIR.glob("*.joblib")) + list(MODEL_DIR.glob("*.pkl"))
    return files

def page_overview():
    st.markdown('<div class="hero"><h1>NephroInsight AI</h1><p>Explainable CKD Classification Research Platform</p><span>Research demonstration • Model evidence • Transparent limitations</span></div>', unsafe_allow_html=True)
    st.write("")
    a,b,c,d = st.columns(4)
    a.metric("Dataset records", "1,659")
    b.metric("Candidate families", "15")
    c.metric("Stage 6 configurations", "22")
    d.metric("Eligible predictors", "51")
    st.subheader("Research platform")
    st.write("Explore the audited dataset, reproduce the reported model comparisons, and review feature-level explainability evidence.")
    st.info("This dataset is described by its uploader as synthetic and educational. This application is not a clinically validated diagnostic, screening, or treatment tool. Do not enter identifiable patient information or use outputs for medical decisions.")
    st.subheader("Research evidence at a glance")
    files = load_research()
    if not files["outer"].empty:
        st.dataframe(files["outer"], use_container_width=True, hide_index=True)
    else:
        st.warning("Research CSVs have not yet been added to research_data/.")
    st.subheader("Application status")
    artifacts = artifact_status()
    if artifacts:
        st.success("Model artifact(s) found: " + ", ".join(p.name for p in artifacts))
    else:
        st.warning("Live prediction is disabled until a final estimator pipeline trained under the documented protocol is exported and reviewed. Research evidence pages remain available.")

def page_dataset():
    st.header("Dataset Explorer")
    st.write("Dataset fingerprint and schema checks based on the public research package.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Records", "1,659")
    c2.metric("Columns", "54")
    c3.metric("SHA-256", "Verified in research run")
    st.markdown("**Class distribution (original dataset labels)**")
    st.dataframe(pd.DataFrame([
        {"Diagnosis": "No-CKD (0)", "Records": 135, "Share": "8.14%"},
        {"Diagnosis": "CKD (1)", "Records": 1524, "Share": "91.86%"}
    ]), use_container_width=True, hide_index=True)
    st.markdown("**Model input schema**")
    st.write(f"{len(NUMERIC)} numeric predictors and {len(CATEGORICAL)} categorical predictors.")
    st.caption("PatientID and DoctorInCharge are excluded from predictors. PatientID is an identifier, not a temporal variable.")
    uploaded = st.file_uploader("Optionally validate your local copy of the original CSV", type=["csv"])
    if uploaded:
        raw = uploaded.getvalue()
        actual = hashlib.sha256(raw).hexdigest()
        df = pd.read_csv(uploaded)
        st.write("Observed shape:", df.shape)
        st.code(actual)
        if actual == EXPECTED_SHA and df.shape == (1659,54):
            st.success("Dataset checksum and dimensions match the audited primary dataset.")
        else:
            st.error("This file does not match the exact audited dataset. It will not be used for any prediction.")

def page_benchmark():
    st.header("Model Benchmark")
    st.caption("Stage 5 fresh nested-CV evidence. Metrics are for the No-CKD minority class where indicated.")
    df = load_research()["outer"]
    if df.empty:
        st.warning("Add the Stage 5 CSV evidence files to research_data/.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)
    if "average_precision_NoCKD_mean" in df.columns:
        st.bar_chart(df.set_index("model")[["average_precision_NoCKD_mean"]])
    st.info("Stage 5 ranking is metric-dependent. Random Forest has the highest mean No-CKD average precision in the fresh run, but its mean No-CKD recall at the fixed 0.5 threshold is only about 0.022. Do not interpret accuracy alone as overall model quality.")

def page_threshold():
    st.header("Threshold & Operating-Point Analysis")
    st.caption("Stage 6 inner-selected procedure results. Kept separate from Stage 5 model-family benchmark.")
    df = load_research()["threshold"]
    if df.empty:
        st.warning("Add stage6_selected_procedure_mean_sd.csv to research_data/.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.write("The threshold was selected using inner out-of-fold probabilities within each outer training fold; the outer test fold was not used to choose it.")
    st.warning("This is a post-Stage-5 exploratory candidate/threshold comparison, not an independent validation cohort.")

def page_explainability():
    st.header("Explainability Evidence")
    st.write("Stage 8 compared fold-contained Full-XGBoost and Boruta-XGBoost explanations.")
    df = load_research()["shap"]
    if df.empty:
        st.warning("Add shap_global_grouped_importance.csv to research_data/.")
        st.write("SHAP raw-margin contributions explain model output movement; they are not causal effects.")
        return
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Global feature importance from the saved research evidence. Local case explanations require fitted fold estimators and are not reconstructed from the aggregate CSV.")

def page_prediction():
    st.header("Prediction Sandbox")
    st.error("Live prediction is not enabled in this repository version because no fitted estimator/preprocessing pipeline is currently committed. Do not use a cross-validation summary table as a prediction model.")
    st.write("Required before enabling this page:")
    st.markdown("""
    1. Select the exact research model/procedure intended for demonstration.
    2. Fit the complete preprocessing + estimator pipeline on the declared training data only.
    3. Export the fitted pipeline with its exact package versions, feature schema, target mapping, threshold, dataset fingerprint and training provenance.
    4. Run parity tests against a held-out test fixture and review leakage risks.
    5. Add the artifact to the private deployment environment; avoid committing sensitive or large artifacts unless approved.
    """)
    st.info("No medical advice or diagnosis is generated by this page.")

def main():
    with st.sidebar:
        st.title("🩺 NephroInsight")
        st.caption("CKD Research Platform")
        page = st.radio("Navigation", [
            "Overview", "Dataset Explorer", "Model Benchmark",
            "Threshold Analysis", "Explainability", "Prediction Sandbox"
        ])
        st.divider()
        st.caption("Research prototype • Not for clinical use")
    pages = {
        "Overview": page_overview, "Dataset Explorer": page_dataset,
        "Model Benchmark": page_benchmark, "Threshold Analysis": page_threshold,
        "Explainability": page_explainability, "Prediction Sandbox": page_prediction
    }
    pages[page]()
    st.divider()
    st.caption("NephroInsight AI • Academic research demonstration • No clinical validation")

if __name__ == "__main__":
    main()
