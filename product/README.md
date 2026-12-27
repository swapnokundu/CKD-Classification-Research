# NephroInsight AI — CKD Research Product

An academic research-demo web application built as a separate product layer over the CKD research workflow. The manuscript/research notebooks remain unchanged.

## Scope and safety

The underlying Kaggle dataset is described by its uploader as synthetic and educational. Its source population and Diagnosis-label generation process have not been independently verified. This is **not** a clinically validated diagnostic, screening, risk-prediction or treatment system. Do not enter identifiable patient information or use outputs for medical decisions.

## Current features

- Research dashboard and dataset schema/fingerprint validation
- Stage 5 fresh nested-CV model benchmark display
- Stage 6 inner-selected threshold/operating-point evidence display
- Stage 8 aggregate SHAP evidence display (when supplied)
- Prediction sandbox that remains disabled until a compatible fitted pipeline and artifact manifest are reviewed

## Why prediction is disabled

The public research repository contains notebooks and evaluation tables, but no committed fitted estimator/preprocessing pipeline. A CV metric table is not a model and cannot generate valid predictions. The app deliberately does not train a new arbitrary model at runtime or infer results from summary metrics.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Research evidence files

Copy the relevant exported CSV evidence into `research_data/`:
- `stage5_model_outer_cv_summary.csv`
- `stage5_model_pooled_oof_summary.csv`
- `stage6_selected_procedure_mean_sd.csv`
- `shap_global_grouped_importance.csv`

These are evidence tables only; they are not fitted models.

## Deploy

Deploy this repository using Streamlit Community Cloud. Set the app entry point to `product/app.py` and Python dependencies to `product/requirements.txt`.

## Model artifact release gate

Before enabling prediction, produce a serialized full pipeline using the exact intended procedure, preserving:
- exact 51-column input schema and categorical/numeric partitions
- original label mapping (0=No-CKD, 1=CKD)
- internal positive class mapping (1=No-CKD, 0=CKD)
- preprocessing fitted only on training rows
- selected algorithm, parameters and threshold
- dataset SHA-256 and training split/provenance
- package versions and a parity-test fixture

Do not claim that Stage 5's highest AP model, Stage 6's inner-selected procedure and Stage 8's XGBoost explanation model are the same model. They are different analyses.

## Evidence boundaries

- Stage 5 fresh-run metrics: nested 5×3 CV; fresh runtime differs from archived run.
- Stage 6: exploratory 22 model/imbalance configurations; decision threshold selected within inner folds.
- Stage 8: cross-fitted SHAP/LIME analysis of Full-XGBoost and Boruta-XGBoost; raw-margin SHAP is not causal.
- No independent clinical cohort validation is present.
