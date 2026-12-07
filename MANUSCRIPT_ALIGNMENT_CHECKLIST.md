# Supervisor alignment checklist — revised manuscript and code package

This checklist maps the supervisor's recorded comments to the matching revised manuscript and project evidence. It distinguishes content revision from fresh experimental execution.

| Supervisor comment | Revised location / artifact | Status and evidence boundary |
|---|---|---|
| Rework Table I; retain Study, Dataset, Proposed Method and Limitations; move reported performance to Discussion | Manuscript Table I; Section V | Completed in the revised manuscript; the literature table is qualitative. |
| Redraw methodology Figure 1 with actual methods and algorithms | Manuscript Fig. 1; `figure_generation/reference_figures/Figure1_Study_Workflow.png` and `.svg` | Redrawn from documented Stage 3B, 5–9 and 12 workflows. |
| Redraw evaluation-design Figure 2 | Manuscript Fig. 2; `figure_generation/reference_figures/Figure2_Evaluation_Designs.png` and `.svg` | Separates nested CV, Stage 12 repeated matched CV and PatientID-ordered holdout. |
| Verify Table citations and dataset reference numbering | In-text citations and References | 38 references; dataset source is [1]. Final publisher metadata and journal style still require author review. |
| Explain SHA-256 fingerprint | Section 3.1 | Explained as a raw-file integrity/version-consistency check, not a predictor or clinical-validity claim. |
| Add feature-selection equations | Section 3.3 | L1-regularised logistic objective and Jaccard stability equation included. |
| Add explainability equations | Section 3.8 | SHAP additive decomposition and LIME local-surrogate objective included. |
| Add equations for evaluation metrics | Section 3.10 | Accuracy, No-CKD precision/recall, F1, specificity, balanced accuracy, macro-F1, MCC, AP, ROC-AUC and Brier score defined. |
| Clarify class imbalance and 22 configurations | Section 3.5; Stage 6 notebook | Clarifies that 22 means model/imbalance configurations, not 22 unique sampling algorithms. |
| Include hyperparameter-optimization values | Section 3.7; Table III; `results/stage5_fresh_rerun/inner_best_parameters_by_fold.csv` | Table III contains configured search grids. Fresh Stage 5 run exports 75 actual fold-specific best-parameter rows (15 models × five outer folds). |
| Report every classifier together with requested metrics | Results Table IV and Section IV-B | All 15 classifiers plus a separate majority baseline; accuracy, No-CKD precision/recall, macro-F1, balanced accuracy, No-CKD AP and ROC-AUC are mean ± SD across five outer folds. |
| Check Stage 12 | Results Tables IX–XI; Stage 12 notebook | Saved five-repeat × five-fold matched results and PatientID-ordered stress test are reported as descriptive, not external or temporal validation. |
| Reduce limitations to 3–4 items | Strengths and Limitations | Four concise limitations retained. |
| Shorten Future Work and Conclusion | Sections VII–VIII | Shortened to supported implications and next steps. |
| Leave author declarations for supervisor | Section IX | Kept for supervisor and all authors to complete. |
| Make novelty clearer | Introduction, Research Gap, Discussion, Conclusion | Framed as a dataset-specific methodological reliability audit, not a new algorithm or biomarker discovery. |

## Fresh execution and result alignment

- Stage 5 was freshly executed in Python 3.13.5 on 7 December 2026: 14/14 code cells passed, zero notebook errors, five outer folds, three inner folds and 15 classifier families.
- The original CSV fingerprint matched: `e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746` (1,659 × 54).
- Actual selected parameters for all 15 models across five outer folds are in `results/stage5_fresh_rerun/inner_best_parameters_by_fold.csv` (75 rows).
- The matching manuscript uses the fresh Stage 5 metrics consistently in the Abstract, Results Table IV, Discussion, Conclusion and ROC-AUC figure. The old Stage 5 summary remains archived and is compared in `results/stage5_fresh_rerun/archived_vs_fresh_comparison.csv`.
- Stages 6, 7, 8, 9 and 12 remain preserved completed outputs from the supplied package and their own recorded environments; they were not all freshly rerun together with Stage 5. Stage 4 is explicitly unexecuted and is excluded from evidence.

## Remaining before journal submission
1. Open the Colab-ready notebook and run all cells in the intended Google Colab runtime; compare the resulting CSVs with the included local fresh-run outputs. If the versions differ, investigate and revise all manuscript values consistently before submission.
2. Obtain the original Kaggle data-card version, access terms/licence, data dictionary and evidence about the Diagnosis-label generation rule.
3. Confirm whether the target journal requires additional experiments or fully nested model/feature selection, and decide on any independent external validation. The internal holdout is not external validation.
4. Complete author declarations, ethics/institutional wording, author contributions, funding, competing interests, acknowledgements, repository URL/DOI and journal-specific format after supervisor/co-author approval.
5. Verify each reference's final bibliographic metadata and all numerical claims against primary sources and source notebooks.
6. The supplied Turnitin AI-writing report belongs to an earlier manuscript version. This revised file has not been re-scored; no detector percentage or editorial outcome is guaranteed. AI assistance is disclosed and all authors must verify the work.
