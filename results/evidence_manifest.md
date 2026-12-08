# Evidence manifest — CKD research package

- Original dataset: 1,659 × 54; SHA-256 checked against `e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746`.
- Stage 3B integrity audit: freshly executed locally; 8/8 code cells completed without error. Dataset shape and SHA-256 matched; no missing cells or duplicate full rows. `PatientID` is sequential and the rows are ordered by it; the diagnosis distribution differs strongly across ID deciles (audit details in `results/stage3b/`).
- Fresh Stage 5 execution: local Python 3.13.5 runtime; all 14 analysis cells completed without error. The notebook has 15 code cells because its first cell is a Colab dependency-install setup cell not executed in the local run. The benchmark used five outer folds, three inner folds and 15 classifier families. See `results/stage5_fresh_rerun/run_metadata.json` and `runtime_environment.txt`.
- Fresh Stage 5 outputs: actual outer-fold predictions/metrics, outer-fold model summaries, pooled summaries, inner-selected procedure outputs, treatment registry, and `inner_best_parameters_by_fold.csv` (75 records). These outputs are included in the Colab-ready notebook and as CSV files.
- Matching manuscript Stage 5 content: the Abstract, methods environment note, Results Table IV, Results narrative, Discussion, Conclusion and Figure 4 use the fresh Stage 5 result set.
- Archived Stage 5 summary remains preserved under `results/stage5/`; archived-vs-fresh deltas are in `results/stage5_fresh_rerun/archived_vs_fresh_comparison.csv`. Do not mix these result sets.
- Stage 6 / Stage 10: preserved from the corrected Stage 6 archive and Stage 10 evidence tables; these were not rerun as part of the fresh Stage 5 execution.
- Stage 7 and Stage 8: saved completed feature-selection and SHAP/LIME results from the supplied package; not freshly rerun in the Stage 5 runtime.
- Stage 9: saved federated-learning simulation outputs. Four clients are partitions of one dataset; no multi-hospital deployment or formal privacy guarantee.
- Stage 12: saved five-repeat, five-fold matched feature-panel results and PatientID-order stress test; descriptive only, not temporal or external validation.
- Stage 4 remains explicitly UNEXECUTED and is excluded from the manuscript's results. A local attempt to execute its full repeated model-fitting grid did not complete, so no Stage 4 model results are claimed.
- Stage 10 consolidates archived outputs; it does not retrain models.
- Figure 1 / Figure 2 are redrawn workflow/evaluation diagrams; Figure 4 is regenerated from the fresh Stage 5 ROC-AUC outer-fold summary.
- The original CSV is not redistributed. The source provenance and Diagnosis-label construction remain unverified. The Stage 3B identifier-order association is not proof of temporal drift; PatientID remains excluded from predictors.
- The manuscript is intentionally excluded from this public code package. The earlier Turnitin report applies to an older manuscript version; the current private revision has not been re-scored.
