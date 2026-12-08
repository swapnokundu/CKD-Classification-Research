# Changelog — supervisor alignment revision, 7 December 2026

## Manuscript alignment and evidence documentation
- Added a detailed supervisor alignment checklist mapping each recorded request to manuscript sections and package artifacts.
- Added the Stage 5 hyperparameter search-space table source and 15-classifier summary provenance to the README.
- Clarified that Table III contains search-grid candidates, not selected per-fold winning parameters; the per-fold winner CSV was absent from the supplied archive.
- Clarified the Stage 6 fold-local XGBoost class-weight implementation. The saved notebook's smoke test and the 110-row candidate output were checked; outer-fold class ratios match the saved training counts.
- Replaced an outdated Stage 6 metadata note that incorrectly said the comparison still needed to be rerun. The saved outputs were generated from the executed notebook containing the fold-local estimator. The numerical CSV evidence was not altered.
- Added explicit notes for Stage 4 (unexecuted), incomplete Stage 3/3B saved execution counters, Stage 9 (single-dataset simulation), and Stage 12 (descriptive repeated CV / record-order test).
- Included no new model experiment and no newly invented result. The revised figures remain generated programmatically from the source workflow.

## Unchanged evidence
- Stage 5 summary values and Stage 6 numerical result files are preserved from saved notebook outputs.
- Stage 4 remains unexecuted; Stage 9 remains a single-dataset simulation; Stage 12 remains descriptive.
- Original source dataset CSV is not redistributed in the package.


## 8 December 2026 — Stage 3B completion and public-package corrections
- Re-executed Stage 3B locally; all 8/8 code cells completed without error and the resulting audit CSV/JSON evidence was added under `results/stage3b/`.
- Updated the execution audit to distinguish the fresh Stage 5 analysis cells from its unexecuted Colab dependency-setup cell (14 analysis cells executed out of 15 total code cells).
- Corrected stale README text about the Stage 5 per-fold winning-parameter CSV; 75 actual fold-specific parameter records are present.
- Removed the manuscript copy from the public GitHub-ready archive; the manuscript remains a separate private author document.
- Stage 4 remains unexecuted and excluded from reported manuscript results; no incomplete Stage 4 model outputs were retained.
