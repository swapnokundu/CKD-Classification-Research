# NephroInsight AI

**Live research demonstration:** https://nephroinsight-ai.streamlit.app

NephroInsight AI is a Streamlit research-product interface built alongside the CKD classification research workflow. It makes selected dataset-audit evidence, model-comparison results, threshold analysis, aggregate explainability results and a reproducible research-demo inference artifact accessible through a browser.

> **Research-use notice:** This is an academic software demonstration, not a clinically validated diagnostic, screening, risk-prediction or treatment tool. The dataset listing describes the source as synthetic and educational; its source population and Diagnosis-label generation process have not been independently verified. Do not enter identifiable patient data or use outputs for medical decisions.

## What the platform contains

- **Overview:** dataset dimensions, eligible predictor count, candidate count and model-artifact status.
- **Dataset Explorer:** expected dimensions, class distribution, predictor schema and SHA-256 fingerprint check for a local copy of the source CSV.
- **Stage 5 Benchmark:** fresh nested 5-fold outer × 3-fold inner evaluation summaries for 15 classifier families.
- **Stage 6 Threshold Analysis:** results from an exploratory comparison of 22 model/imbalance configurations and inner-fold threshold selection.
- **Stage 8 Explainability:** aggregate grouped SHAP importance for the saved cross-fitted analyses.
- **Prediction Sandbox:** single-record and CSV batch research-demo inference using a separately exported full-data artifact.
- **CSV export:** downloadable model-output records with an explicit statement that clinical CKD probability is unavailable.

## Research context

The primary dataset contains **1,659 rows and 54 columns**. PatientID and constant DoctorInCharge are excluded, leaving **51 predictors: 33 numeric and 18 categorical**. The original target distribution is 135 No-CKD records and 1,524 CKD records.

The fresh Stage 5 benchmark evaluates 15 classifier families using nested stratified cross-validation (5 outer folds × 3 inner folds). The separate Stage 6 analysis compares 22 model/imbalance configurations and selects decision thresholds using inner-fold out-of-fold predictions. These are different analyses and must not be conflated.

The deployed prediction artifact is a separate full-data refit for interactive software demonstration. Its artifact-selection OOF quantities are not independent validation metrics and must not be presented as validation performance.

## Interpreting the prediction output

The prediction page reports:
- the model-selected class (CKD or No-CKD);
- the model's **No-CKD class score**;
- the threshold used to assign the class; and
- a plain-language decision explanation.

The No-CKD class score is **not** a person's chance of having or avoiding CKD. The app explicitly shows **Clinical CKD risk: Not available** because the current dataset and evaluation do not support a clinically calibrated risk estimate. For example, a 1.4% No-CKD class score must not be interpreted as a 98.6% chance of CKD.

## Repository and artifact layout

- **app.py:** Streamlit dashboard and navigation.
- **inference.py:** model loading, input-schema checks and prediction wrapper.
- **estimators.py:** custom estimator class required when loading the saved pipeline.
- **schema.py:** canonical feature schema and source-data fingerprint.
- **train_export_model.py:** verified artifact-training/export workflow.
- **research_data/:** selected Stage 5, Stage 6 and Stage 8 evidence CSVs.
- **models/ckd_final_pipeline.joblib:** research-demo model artifact.
- **models/artifact_metadata.json:** model metadata, schema defaults/ranges and decision threshold.
- **models/final_artifact_candidate_selection.csv:** artifact candidate selection summary.

The model artifacts are currently committed to the public product/nephroinsight-ai branch so the public Streamlit demo can load the model. The original dataset CSV is **not** included. The model files themselves are publicly downloadable; review dataset terms and institutional/supervisor requirements before redistributing or reusing them.

## Run locally

From the repository root, using Python 3.13:

~~~bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# Ubuntu/macOS:
# source .venv/bin/activate

python -m pip install -r product/requirements.txt
python -m streamlit run product/app.py
~~~

The model artifact is included in this product branch, so the Prediction Sandbox can load without retraining. The source CSV is required only if you intend to rerun the artifact-training workflow or independently reproduce the dataset audit. Obtain it from its source, check the source terms, and verify its SHA-256 before use.

## Rebuild the research-demo model artifact

From the repository root:

~~~bash
python product/train_export_model.py --csv "/path/to/Chronic_Kidney_Dsease_data.csv"
~~~

The script verifies the expected SHA-256 and 1,659 × 54 dimensions, excludes PatientID and DoctorInCharge, uses the 33 numeric and 18 categorical predictors, compares the 22 Stage 6 candidate procedures using 3-fold OOF No-CKD Average Precision (with balanced-accuracy tie-break), selects a Youden-J threshold from those same OOF predictions, and refits the selected pipeline on all 1,659 records for demonstration.

**Important:** those 3-fold OOF quantities are used for artifact selection only. They are not independent validation metrics, are not the Stage 5 or Stage 6 manuscript results, and must not be reported as unbiased generalization performance. The full-data refit is a software demo artifact, not a new research experiment.

## Deploy

The public application is hosted on Streamlit Community Cloud:
- **App:** https://nephroinsight-ai.streamlit.app
- **Repository:** swapnokundu/CKD-Classification-Research
- **Branch:** product/nephroinsight-ai
- **Main file:** product/app.py
- **Dependencies:** product/requirements.txt

New commits to the configured branch can trigger a cloud rebuild. The original research main branch remains separate; product changes are maintained on product/nephroinsight-ai until the pull request is reviewed and merged.

## Do not conflate research stages

- **Stage 5:** fresh nested 5×3 CV of 15 classifier families.
- **Stage 6:** exploratory 22 model/imbalance configurations and inner-fold threshold selection.
- **Stage 8:** cross-fitted SHAP/LIME analyses of Full-XGBoost and Boruta-XGBoost.
- **Product artifact:** separate full-data refit for demo inference; not a new external validation result.

SHAP contributions are on the model raw-margin scale, not probabilities or causal effects. The current work has no independent clinical cohort, prospective evaluation, clinical validation or real multi-hospital federation. Stage 9 is a single-dataset simulation, not a real institutional federation.

## Further portfolio notes

See PORTFOLIO_MSC.md for a CV-ready project description, an adaptable statement-of-purpose paragraph, and points to discuss in an MSc interview. See DEMO_SCRIPT.md for a short guided demonstration outline.
