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
