# CKD Research Workflow — reproducibility package

## Scope

A methodological reliability and explainability audit of a 1,659-record CKD-labelled Kaggle dataset. The dataset listing describes the resource as synthetic and educational; its source population, generation process and Diagnosis-label assignment rule have not been independently verified. This work is not a clinically validated diagnostic, screening or future-risk prediction system.

## Package structure

- `notebooks/`: Stage 1–10 and Stage 12 notebooks; Stage 11 is a literature/provenance desk review.
- `documentation/`: Stage 11 novelty and provenance review.
- `figure_generation/`: Python source and the revised, programmatically generated figures (PNG + SVG).
- `results/stage3b/`: freshly executed primary-dataset integrity audit, class distribution, identifier-order analysis and feature association tables.
- `results/stage5/`: archived saved-output 15-classifier metrics, imbalance treatment registry and configured hyperparameter search grid.
- `results/stage5_fresh_rerun/`: fresh Stage 5 nested-CV outputs, including 75 fold-specific best-parameter records.
- `results/stage6/`: corrected 22-candidate archive, per-fold CSVs and metadata.
- `results/stage10/`: Stage 6 evidence-consolidation tables and execution audit.
- `results/package_notebook_execution_audit.csv`: saved notebook execution-count audit.
- `MANUSCRIPT_ALIGNMENT_CHECKLIST.md`: supervisor comment → manuscript section / code evidence mapping and remaining author actions.

## Research product — NephroInsight AI

A separate Streamlit research-demonstration interface is maintained on the product/nephroinsight-ai branch. It combines selected dataset-audit results, Stage 5/6/8 evidence visualizations and a research-demo inference interface.

- **Live demonstration:** https://nephroinsight-ai.streamlit.app
- **Product source:** [product/](https://github.com/swapnokundu/CKD-Classification-Research/tree/product/nephroinsight-ai/product)
- **MSc portfolio notes:** [product/PORTFOLIO_MSC.md](product/PORTFOLIO_MSC.md)
- **Demo script:** [product/DEMO_SCRIPT.md](product/DEMO_SCRIPT.md)

The application is an academic software demonstration, not a clinically validated diagnostic or risk-prediction tool. The dataset is described by its uploader as synthetic and educational; independent clinical validation is not available. The product branch is separate from main pending review of its open pull request.

## Dataset

Source: https://www.kaggle.com/datasets/rabieelkharoua/chronic-kidney-disease-dataset-analysis

Expected SHA-256: `e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746`

Expected dimensions: 1,659 rows × 54 columns. Excluding `PatientID` and constant `DoctorInCharge` leaves 51 predictors (33 numeric and 18 categorical). Internal model coding: No-CKD = 1 (minority positive); CKD = 0.

The original CSV is not included in this ZIP. Obtain it from the dataset source, verify its applicable terms and calculate its SHA-256 before running the primary notebooks.

## Recommended workflow and stage interpretation

1. Stages 1–2 are archived preparatory work. Stage 3 is an auxiliary UCI benchmark and must not be pooled with primary Kaggle results.
2. Stage 3B is the completed primary-dataset integrity audit (8/8 code cells). It checks the checksum, dimensions, label distribution, missingness, duplicates, constants, feature associations and PatientID ordering. See `results/stage3b/README.md`.
3. Stage 4 remains explicitly **UNEXECUTED** and is excluded from the manuscript evidence.
4. Stage 5 evaluates 15 classifier families with nested stratified CV (5 outer × 3 inner folds). Inner search maximizes No-CKD average precision. The fresh run outputs are in `results/stage5_fresh_rerun/`.
5. Stage 6 evaluates 22 model/imbalance configurations and selects a threshold from inner-fold out-of-fold predictions. The corrected notebook computes XGBoost `scale_pos_weight` within each estimator fit from that fit's training labels. The saved candidate results include 110 outer-fold rows; the outer-fit class-count ratios were checked against the saved values.
6. Stage 7 performs fold-specific L1, RFE and Boruta selection.
7. Stage 8 performs cross-fitted SHAP and repeated LIME analyses. SHAP contributions are on the model raw-margin scale, not probabilities or causal effects.
8. Stage 9 is a four-client simulation created by partitioning one dataset. It is not a real institutional federation and includes no secure aggregation or differential privacy.
9. Stage 10 consolidates saved evidence; it does not retrain models.
10. Stage 11 is a desk review, not an executable notebook.
11. Stage 12 compares predefined feature panels using repeated matched stratified CV and performs one PatientID-order stress test. Neither is external or temporal validation.

## Stage 5 results

`results/stage5/` preserves the archived Stage 5 result set. Do not mix those values with the fresh result set.

`results/stage5_fresh_rerun/` contains the fresh nested-CV results used for the matching private revised manuscript: outer-fold metrics, mean ± SD summaries, pooled out-of-fold summaries, inner-selected-procedure results, treatment registry, and `inner_best_parameters_by_fold.csv` with 75 actual winning-parameter records (15 classifiers × five outer folds). The majority classifier is a separate baseline, not one of the 15 classifier families.

The fresh Stage 5 notebook contains 15 code cells: 14 analysis cells have saved execution counts and outputs; the first cell is a Colab dependency-install setup cell that was not run in the local benchmark environment because the pinned packages were already installed and version-checked. Run all cells in Colab for independent reproduction.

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
- See `results/package_notebook_execution_audit.csv` for notebook execution counters. Stage 3 remains partially executed (16/17 code cells); Stage 3B is now complete (8/8); the fresh Stage 5 notebook has 14/15 code cells executed because the first cell is dependency setup; Stage 4 remains unexecuted. Stages 6–9 and 12 have preserved earlier execution outputs, but were not freshly rerun in this package revision.

## Citation and release

Before public release, authors should confirm supervisor/co-author approval, dataset terms, preferred citation and a license for their own code. The manuscript is intentionally excluded from this public code package. No software license is imposed by this package.
