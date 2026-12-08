# Start here — CKD research package (Stage 3B + Stage 5 fresh-run update)

This public code package contains the CKD reliability-audit workflow, archived notebooks/results, a completed Stage 3B primary-dataset integrity audit, the fresh Stage 5 benchmark outputs, and supporting figures/documentation. The manuscript is intentionally excluded from this public repository.

## Recommended reading order
1. Read `README.md` for dataset fingerprint, stage interpretation and evidence caveats.
2. Read `MANUSCRIPT_ALIGNMENT_CHECKLIST.md` for the supervisor-request-to-artifact mapping.
3. Read `results/stage3b/README.md` for the completed primary-dataset integrity audit.
4. Read `results/stage5_fresh_rerun/README.md` for the fresh Stage 5 execution record and comparison with archived metrics.
5. Open `notebooks/14_Stage5_Fresh_Execution_ColabReady.ipynb` in Google Colab and run all cells to independently reproduce Stage 5. It asks for the original CSV and checks its SHA-256 before fitting models.
6. Inspect `results/stage5_fresh_rerun/inner_best_parameters_by_fold.csv` for 75 actual fold-specific winning parameter records (15 classifiers × five outer folds).

## What was freshly executed
- Stage 3B primary-dataset integrity audit: SUCCESS, 8/8 code cells executed locally; results and audit metadata are saved under `results/stage3b/`.
- Stage 5 nested benchmark: SUCCESS, all 14 analysis cells executed with zero notebook error outputs; the notebook has 15 code cells total because its first cell is a Colab dependency-install setup cell that was not run in the local benchmark environment. The benchmark covers 15 classifier families, five outer folds and three inner folds.
- Runtime: Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0; imbalanced-learn 0.14.1; XGBoost 3.1.3; LightGBM 4.6.0; CatBoost 1.2.8.
- Dataset: 1,659 × 54; expected SHA-256 verified.
- The private revised manuscript uses the fresh Stage 5 results consistently in its Abstract, Section 3.9, Results Table IV, Discussion, Conclusion and ROC-AUC figure; the manuscript itself is not included in this public code package.

## Evidence cautions
- Stage 3B and the Stage 5 benchmark were executed in a local Python runtime, not inside Google Colab. The Stage 5 notebook is Colab-ready; independently run all cells in Colab to reproduce. Hardware or package/runtime differences can change numerical results.
- Archived Stage 5 metrics are preserved separately for audit; they are not mixed into the fresh manuscript result. See `archived_vs_fresh_comparison.csv`.
- Stages 6, 7, 8, 9 and 12 use their preserved completed outputs and stage-specific metadata; they were not all freshly rerun in the Stage 5 runtime.
- Stage 4 remains explicitly UNEXECUTED and is excluded from the manuscript's results.
- Stage 10 consolidates saved outputs; it does not retrain models.
- The original Kaggle CSV is not redistributed. The source and Diagnosis-label generation provenance remain unverified.
- Stage 9 is a single-dataset partition simulation, not multi-hospital FL or a formal privacy mechanism.
- Stage 12 is a descriptive matched feature-panel comparison and PatientID-order stress test, not external or temporal validation.
- The Turnitin report was generated for an earlier manuscript. The revised manuscript has not been re-scored; no detector percentage or acceptance result is guaranteed.
