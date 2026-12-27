# NephroInsight AI

A Streamlit research-product layer built separately from the CKD manuscript/reproducibility workflow. Existing notebooks and research evidence remain unchanged.

## Scope and safety

The source Kaggle listing describes the dataset as synthetic and educational. The source population and Diagnosis-label generation rule are not independently verified in this package. **This is not a clinically validated diagnostic, screening, risk-prediction or treatment system.** Do not enter identifiable patient information or use outputs for medical decisions.

## Included

- Professional Streamlit dashboard
- Audited dataset schema and SHA-256 check
- Stage 5 fresh nested-CV benchmark visualization
- Stage 6 22-candidate threshold/operating-point evidence
- Stage 8 aggregate SHAP grouped-importance visualization
- Single-record and CSV batch inference after a model artifact is created
- Downloadable CSV outputs

## 1. Install

From the repository root:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Ubuntu/macOS: source .venv/bin/activate
pip install -r product/requirements.txt
```

## 2. Create the model artifact

The original data CSV is intentionally not included in the repository. Obtain the exact audited CSV from its source and check the dataset terms. Then run from repository root:

```bash
python product/train_export_model.py --csv "/path/to/Chronic_Kidney_Dsease_data.csv"
```

The script verifies the expected SHA-256 and 1,659 × 54 dimensions, excludes PatientID/DoctorInCharge, uses the exact 33 numeric and 18 categorical Stage 6 feature lists, builds the 22 Stage 6 candidate pipelines, selects one with 3-fold OOF No-CKD Average Precision (tie-break by balanced accuracy), selects a Youden-J threshold from those same OOF probabilities, and refits the selected full pipeline on all 1,659 records for demonstration.

It writes:
- `product/models/ckd_final_pipeline.joblib`
- `product/models/artifact_metadata.json`
- `product/models/final_artifact_candidate_selection.csv`

**The OOF quantities here are used only for artifact selection; they are not independent validation metrics and must not be reported as model-performance evidence.** The full-data refit is for interactive software demonstration, not a new research experiment.

## 3. Run locally

```bash
streamlit run product/app.py
```

Research pages work without the model package. The Prediction Sandbox unlocks only after the model and metadata files exist.

## 4. Deploy

Use Streamlit Community Cloud:
- Repository: `swapnokundu/CKD-Classification-Research`
- Branch: `product/nephroinsight-ai`
- Main file: `product/app.py`
- Requirements: `product/requirements.txt`

The generated model artifact is gitignored by default. Make it available through a private deployment workflow or approved secure artifact storage; do not commit a model/data file until dataset terms, privacy, artifact size and supervisor approval are reviewed.

## Do not conflate research stages

- Stage 5: fresh nested 5×3 CV of 15 classifier families.
- Stage 6: exploratory 22 model/imbalance configurations and inner-fold threshold selection.
- Stage 8: cross-fitted SHAP/LIME analysis of Full-XGBoost and Boruta-XGBoost.
- Product model artifact: a separate full-data refit for demo inference, not one of the CV validation folds.

Stage 8 SHAP contributions are on the raw-margin scale and are not causal effects. No independent clinical cohort, prospective evaluation or clinical deployment validation is available.
