# CKD Research Workflow — reproducibility package

## Scope

A methodological reliability and explainability audit of a 1,659-record CKD-labelled Kaggle dataset. The dataset listing describes the resource as synthetic and educational; its source population, generation process and Diagnosis-label assignment rule have not been independently verified. This work is not a clinically validated diagnostic, screening or future-risk prediction system.

## Package structure

- `notebooks/`: Stage 1–10 and Stage 12 notebooks; Stage 11 is a literature/provenance desk review.
- `documentation/`: Stage 11 novelty and provenance review.
- `figure_generation/`: Python source and the revised, programmatically generated figures (PNG + SVG).
- `results/stage5/`: saved-output 15-classifier metrics, imbalance treatment registry and configured hyperparameter search grid.
- `results/stage6/`: corrected 22-candidate archive, per-fold CSVs and metadata.
- `results/stage10/`: Stage 6 evidence-consolidation tables and execution audit.
- `results/package_notebook_execution_audit.csv`: saved notebook execution-count audit.
- `MANUSCRIPT_ALIGNMENT_CHECKLIST.md`: supervisor comment → manuscript section / code evidence mapping and remaining author actions.

## Dataset

Source: https://www.kaggle.com/datasets/rabieelkharoua/chronic-kidney-disease-dataset-analysis

Expected SHA-256: `e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746`

Expected dimensions: 1,659 rows × 54 columns. Excluding `PatientID` and constant `DoctorInCharge` leaves 51 predictors (33 numeric and 18 categorical). Internal model coding: No-CKD = 1 (minority positive); CKD = 0.

The original CSV is not included in this ZIP. Obtain it from the dataset source, verify its applicable terms and calculate its SHA-256 before running the primary notebooks.

## Recommended workflow and stage interpretation

1. Stage 3B audits the dataset checksum, dimensions, label distribution, missingness, duplicates, constants and PatientID ordering.
2. Stages 1–2 are archived preparatory work; Stage 3 is an auxiliary UCI benchmark and must not be pooled with primary Kaggle results.
3. Stage 4 is explicitly **UNEXECUTED** and is excluded from the manuscript evidence.
4. Stage 5 evaluates 15 classifier families with nested stratified CV (5 outer × 3 inner folds). Inner search maximizes No-CKD average precision.
5. Stage 6 evaluates 22 model/imbalance configurations and selects a threshold from inner-fold out-of-fold predictions. The corrected notebook computes XGBoost `scale_pos_weight` within each estimator fit from that fit's training labels. The saved candidate results include 110 outer-fold rows; the outer-fit class-count ratios were checked against the saved values.
6. Stage 7 performs fold-specific L1, RFE and Boruta selection.
7. Stage 8 performs cross-fitted SHAP and repeated LIME analyses. SHAP contributions are on the model raw-margin scale, not probabilities or causal effects.
8. Stage 9 is a four-client simulation created by partitioning one dataset. It is not a real institutional federation and includes no secure aggregation or differential privacy.
9. Stage 10 consolidates saved evidence; it does not retrain models.
10. Stage 11 is a desk review, not an executable notebook.
11. Stage 12 compares predefined feature panels using repeated matched stratified CV and performs one PatientID-order stress test. Neither is external or temporal validation.

## Stage 5 saved results

`results/stage5/stage5_outer_cv_classifier_summary.csv` contains saved five-outer-fold mean ± SD values for accuracy, No-CKD precision/recall, macro-F1, balanced accuracy, No-CKD AP and ROC-AUC. The majority classifier is retained only as a baseline, not counted as one of the 15 classifier families. These values were extracted from the saved executed notebook outputs; they were not freshly rerun during this package revision.

`results/stage5/stage5_hyperparameter_search_space.csv` records the exact candidate parameter grids configured in the Stage 5 notebook. These are search candidates, not the winning parameter values for each fold. A complete Stage 5 run writes the per-fold winners to `inner_best_parameters_by_fold.csv`; that generated winners CSV was not present in the uploaded bundle.

## Corrected Stage 6 summary

- 22 candidate configurations × 5 outer folds = 110 candidate-fold records.
- The inner-selected procedure chose XGBoost without resampling in four folds and LightGBM without resampling in one fold.
- Pooled No-CKD recall increased from 0.2296 at threshold 0.50 to 0.6963 at the inner-selected thresholds, while No-CKD precision decreased from 0.8611 to 0.2892. Balanced accuracy increased from 0.6132 to 0.7724, but accuracy decreased from 0.9343 to 0.8360. This is an operating-point trade-off, not an all-metric improvement.
- The class-weighted XGBoost wrapper computes the weight separately inside each `.fit()` call. The saved notebook contains a smoke-test assertion, and the saved outer-fold ratios match their saved training-fold class counts.

## Manuscript alignment

The revised manuscript reorganises Table I as a qualitative comparison (study, dataset, proposed method, comparison limitation), redraws Figures 1 and 2 from the notebook workflow, adds the SHA-256 rationale and feature-selection / SHAP / LIME / evaluation equations, and adds a hyperparameter search-grid table. Table IV contains all 15 Stage 5 classifier families plus the separate majority baseline, with accuracy, class-specific precision/recall, macro-F1, balanced accuracy, No-CKD AP and ROC-AUC. The bibliography contains 38 references with matching in-text citations. See `MANUSCRIPT_ALIGNMENT_CHECKLIST.md` for the detailed mapping and remaining author actions.

## Reproducibility and limitations

- The dataset uploader's synthetic/educational description is attributed to the uploader; the CSV cannot verify provenance or label-generation rules.
- PatientID is excluded from model predictors; its order is assessed separately and is not treated as a timestamp.
- Stage 6 candidate comparisons are exploratory because the candidate set was defined after inspecting Stage 5 results.
- Stage 12 feature-panel differences are descriptive and post-selection; they are not inferential proof or validated biomarkers.
- No independent clinical cohort, prospective validation or real multi-hospital federation is available.
- See `results/package_notebook_execution_audit.csv` for notebook execution counters. A notebook with saved outputs is not equivalent to a fresh end-to-end rerun in this environment. Stage 3 and Stage 3B have incomplete execution counters in the uploaded package audit; Stage 4 is unexecuted.

## Citation and release

Before public release, authors should insert the repository URL, confirm author/supervisor approval, dataset terms, preferred citation and a license for their own code. No software license is imposed by this package.
