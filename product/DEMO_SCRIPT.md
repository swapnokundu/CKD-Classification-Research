# NephroInsight AI — 90-second demonstration script

**Live app:** https://nephroinsight-ai.streamlit.app

## Before the demo
- Open the live app and confirm it has finished loading.
- Use only the default demonstration inputs.
- Do not enter identifiable patient information or any real patient's health data.

## Walkthrough

**0–15 seconds — Overview**  
"This is NephroInsight AI, a research demonstration built around my CKD classification study. The dashboard summarizes the dataset dimensions, predictor schema and model-artifact status."

**15–30 seconds — Dataset Explorer**  
"The primary dataset contains 1,659 records and 54 columns. Two fields are excluded from the model predictors, leaving 51 predictors: 33 numeric and 18 categorical. The page also shows the class distribution and a SHA-256 fingerprint check."

**30–45 seconds — Benchmark and threshold analysis**  
"Stage 5 compares 15 classifier families using nested five-fold outer and three-fold inner cross-validation. Stage 6 is a separate exploratory analysis of 22 model and imbalance configurations with thresholds selected within the inner-fold procedure. These stages answer different questions and their metrics should not be mixed."

**45–60 seconds — Explainability**  
"This page presents aggregate SHAP feature-importance evidence from the research analysis. These raw-margin contributions describe model behaviour; they are not causal effects or a local explanation for a new record."

**60–80 seconds — Prediction Sandbox**  
"The sandbox accepts a single demonstration record or a CSV batch and returns the model-selected class, its No-CKD class score, the decision cutoff and a downloadable output. The score is not a person's clinical CKD probability."

**80–90 seconds — Limitations**  
"The dataset listing describes the source as synthetic and educational, and its label-generation process is not independently verified. There is no independent clinical validation, so this platform is not for diagnosis or medical decisions."

## Questions to prepare for
- Why were nested cross-validation and separate threshold analysis used?
- Why can a threshold change recall and precision in opposite directions?
- What does the No-CKD model score mean?
- Why is clinical CKD probability shown as unavailable?
- What external validation would be needed before a clinical study?
