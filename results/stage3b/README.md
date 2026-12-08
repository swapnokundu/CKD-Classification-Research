# Stage 3B — primary dataset integrity audit

## Execution record
- Status: successfully executed locally; all 8/8 code cells completed without a notebook error.
- Dataset dimensions: 1,659 rows × 54 columns.
- SHA-256: `e36788fb35b09823cdacf6303df2d37be8e4e8c7d871cdfc3736b72fec6b4746` (matches the expected dataset fingerprint).
- Missing cells: 0. Full-row duplicates: 0. `PatientID` values are unique, sequential from 1 to 1,659, and the source rows are already sorted by `PatientID`.
- Working target mapping: 0 = No-CKD (135 records); 1 = CKD (1,524 records). Confirm this mapping against the dataset card/data dictionary before publication.

## Important identifier-order signal
The chi-square test across `PatientID` deciles returned p = 6.8314e-26. The No-CKD odds in the last decile versus all earlier deciles were 7.7489 (Fisher exact p = 5.3461e-21). This is an identifier-order association, not proof of temporal drift: the meaning of `PatientID` order is undocumented. `PatientID` must remain excluded from every predictive model.

## Included evidence
- `audit_metadata.json` — machine-readable run metadata and gate decision.
- `data_quality.csv` — per-column data quality summary.
- `target_distribution.csv` — class counts and percentages.
- `patientid_decile_label_audit.csv` — class distribution by identifier decile.
- `numeric_feature_target_association.csv` — numeric/ordinal feature screen.
- `categorical_feature_target_association.csv` — nominal feature association screen.
- `numeric_feature_ranges.csv` — numeric feature ranges/cardinality.
- `CKD_Stage3B_Primary1659_Audit.zip` — same evidence files packaged by the notebook.

This is an integrity and dataset-structure audit. It does not verify the dataset generator, source population, or how the `Diagnosis` labels were assigned. The Kaggle uploader's synthetic/educational description remains attributed to the uploader, not independently verified.
