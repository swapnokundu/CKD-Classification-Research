# Start here — CKD research package (Stage 5 fresh-run update)

This package contains the CKD reliability-audit workflow, the original archived notebooks/results, a fresh Stage 5 execution, a Colab-ready Stage 5 notebook with its real execution outputs, and the revised manuscript aligned to that fresh Stage 5 result set.

## Recommended reading order
1. Read `README.md` for dataset fingerprint, stage interpretation and evidence caveats.
2. Read `MANUSCRIPT_ALIGNMENT_CHECKLIST.md` to map the supervisor's recording to the manuscript/code.
3. Read `results/stage5_fresh_rerun/README.md` for the fresh Stage 5 execution record and comparison with archived metrics.
4. Open `notebooks/14_Stage5_Fresh_Execution_ColabReady.ipynb` in Google Colab and run all cells to reproduce Stage 5. It asks for the original CSV and checks its SHA-256 before fitting models.
5. Inspect `results/stage5_fresh_rerun/inner_best_parameters_by_fold.csv` for 75 actual fold-specific winning parameter records (15 classifiers × five outer folds).
6. Use `manuscript/CKD_Manuscript_Supervisor_Revised_Stage5Fresh.docx` as the matching manuscript copy.

## What was freshly executed
- Stage 5 nested benchmark: SUCCESS, 14/14 code cells executed, zero notebook error outputs, 15 classifier families, five outer folds and three inner folds.
- Runtime: Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0; imbalanced-learn 0.14.1; XGBoost 3.1.3; LightGBM 4.6.0; CatBoost 1.2.8.
- Dataset: 1,659 × 54; expected SHA-256 verified.
- Fresh Stage 5 results are used consistently in the matching manuscript's Abstract, Section 3.9, Results Table IV, Discussion, Conclusion and ROC-AUC figure.

## Evidence cautions
- The new Stage 5 execution is a local Python run, not an execution performed inside Google Colab. The notebook is Colab-ready and contains the actual local run outputs; independently run all cells in Colab to reproduce. Hardware or package/runtime differences can change numerical results.
- Archived Stage 5 metrics are preserved separately for audit; they are not mixed into the fresh manuscript result. See `archived_vs_fresh_comparison.csv`.
- Stages 6, 7, 8, 9 and 12 use their preserved completed outputs and stage-specific metadata; they were not all freshly rerun in the Stage 5 runtime.
- Stage 4 remains explicitly UNEXECUTED and is excluded from the manuscript's results.
- Stage 10 consolidates saved outputs; it does not retrain models.
- The original Kaggle CSV is not redistributed. The source and Diagnosis-label generation provenance remain unverified.
- Stage 9 is a single-dataset partition simulation, not multi-hospital FL or a formal privacy mechanism.
- Stage 12 is a descriptive matched feature-panel comparison and PatientID-order stress test, not external or temporal validation.
- The Turnitin report was generated for an earlier manuscript. The revised manuscript has not been re-scored; no detector percentage or acceptance result is guaranteed.
