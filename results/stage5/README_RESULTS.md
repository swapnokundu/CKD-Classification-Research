# Stage 5 saved-output evidence

The CSV summaries in this folder were extracted from the saved outputs of the executed Stage 5 notebook contained in this package. They were **not freshly rerun** during this package update. `stage5_outer_cv_classifier_summary.csv` reports the mean and standard deviation across the five outer test folds. The majority-class baseline is retained as a reference row and is not one of the 15 classifier families.

`stage5_hyperparameter_search_space.csv` records the exact parameter grids configured in the Stage 5 notebook. These are search candidates, not the winning parameter values for each fold. The Stage 5 notebook writes the per-fold winners to `inner_best_parameters_by_fold.csv` when it is run to completion; that generated run archive was not present in the uploaded ZIP, so its per-fold winning values are not reproduced here.

Positive class: No-CKD (internal label 1) for precision, recall, average precision and ROC-AUC. Macro-F1 averages class-specific F1 values.
