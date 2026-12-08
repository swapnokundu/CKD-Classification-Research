# Stage 5 fresh execution — evidence note

## Actual run
- Status: SUCCESS; 14 analysis code cells executed with zero notebook error outputs. The notebook contains 15 code cells total because its first cell is a Colab `%pip` dependency-install setup cell that was intentionally not run in the local benchmark environment; the pinned dependencies were already installed and version-checked.
- Runtime: 9.54 minutes.
- Environment: Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0; imbalanced-learn 0.14.1; XGBoost 3.1.3; LightGBM 4.6.0; CatBoost 1.2.8.
- Dataset: 1659 × 54.
- SHA-256: `e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746` (matched the expected primary dataset checksum).
- Experimental design: five outer stratified folds, three inner folds, 15 classifier families; No-CKD is the minority positive class; model selection uses inner-fold No-CKD average precision.

## Newly exported result files
- `inner_best_parameters_by_fold.csv`: 75 rows (15 models × five outer folds), including actual best parameter values and inner best AP.
- `outer_fold_model_results.csv`: outer-fold metrics for each classifier.
- `model_outer_cv_summary.csv`: mean ± SD across outer folds.
- `model_pooled_oof_summary.csv`: pooled out-of-fold metrics.
- `inner_selected_procedure_fold_results.csv` and `inner_selected_procedure_oof_summary.csv`: nested inner-selected model procedure outputs.
- `top3_model_shortlist.csv`, `model_imbalance_treatments.csv`, and `run_metadata.json`.

## Important comparison with the archived Stage 5 result
The fresh run does not reproduce every archived metric exactly. The XGBoost row differs materially, and the LDA row differs slightly. The fresh run ranks Random Forest highest on mean No-CKD average precision (0.5272 ± 0.0442), followed by CatBoost (0.5155 ± 0.0353), then XGBoost (0.5111 ± 0.0591). The archived paper/package summary had XGBoost at 0.5301 ± 0.0543. The comparison CSV gives all deltas.

This is consistent with a difference in runtime/library versions: the archived Stage 5 notebook output recorded Python 3.13.18 and NumPy 2.4.6, while this fresh run used Python 3.13.5 and NumPy 2.3.5 (and scikit-learn 1.8.0 / XGBoost 3.1.3). **The matching revised manuscript now uses the fresh Stage 5 results consistently** in the Abstract, Results Table IV, Results narrative, Discussion, Conclusion and ROC-AUC figure. The archived Stage 5 summary remains preserved separately for audit; see the comparison CSV. For the closest independent reproduction, use the pinned dependency cell in the supplied Colab notebook and record the Python runtime version. If a new Colab execution produces different values, do not combine them with the current manuscript silently—compare the exported CSVs and update all affected paper sections together.

## Colab instructions
1. Open `CKD_Stage5_Fresh_Colab_Notebook.ipynb` in Google Colab.
2. Run all cells from the top. The setup cell installs the pinned Python packages.
3. Upload the original CSV when prompted. The checksum is verified before modelling.
4. After execution, download the generated `CKD_Stage5_Primary1659_Results.zip` from the notebook output.

The original CSV is not redistributed in this ZIP. No values were manually inserted into notebook outputs; the embedded output was captured from the recorded fresh execution. The fresh execution was performed in the current Python runtime, not inside Google Colab; the notebook is Colab-ready for independent reproduction. Run the dependency-install setup cell when using a fresh Colab runtime.
