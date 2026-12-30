# NephroInsight AI — MSc Portfolio Notes

**Live demonstration:** https://nephroinsight-ai.streamlit.app  
**Source repository:** https://github.com/swapnokundu/CKD-Classification-Research  
**Product branch:** product/nephroinsight-ai

These notes are a starting point for an MSc application. Before submitting, edit them so that every statement accurately reflects your own contribution and your supervisor/co-authors' roles. Do not claim clinical validation, medical deployment, or an externally validated CKD probability model.

## 1. CV entry

**NephroInsight AI — Explainable Machine Learning Research Platform**  
*Python, scikit-learn, XGBoost, LightGBM, imbalanced-learn, Streamlit, SHAP, LIME, GitHub*

- Developed a browser-based research demonstration that brings together CKD-labelled dataset auditing, classifier benchmarking, threshold analysis, aggregate explainability evidence and model inference.
- Worked with a 1,659-record, 54-column dataset; excluded identifier/non-informative fields and used a 51-predictor schema (33 numeric, 18 categorical).
- Evaluated 15 classifier families with nested 5×3 cross-validation and separately examined 22 model/imbalance configurations with inner-fold threshold selection.
- Implemented a Streamlit interface for single-record and CSV batch research-demo inference, with downloadable outputs and explicit interpretation safeguards.
- Published the application and supporting code on GitHub and deployed a public demonstration using Streamlit Community Cloud.

**Evidence and limitation:** The dataset listing describes the data as synthetic and educational; provenance and target-label generation are not independently verified. The application is not clinically validated and does not estimate an individual's clinical CKD probability.

## 2. Short project description for an application form

NephroInsight AI is an explainable-machine-learning research platform developed to make a CKD classification study easier to inspect and demonstrate. It combines dataset-integrity checks, a nested cross-validation benchmark of 15 classifier families, a separate threshold-analysis workflow over 22 model/imbalance configurations, aggregate SHAP explainability results, and a Streamlit inference interface. The application supports single-record and CSV batch demonstrations and publishes its code and model artifact for reproducibility. The underlying dataset is described by its uploader as synthetic and educational, so the platform is explicitly positioned as a research demonstration rather than a clinically validated diagnostic or risk-prediction tool.

## 3. Adaptable SOP paragraph

My interest in applied machine learning has grown through a research project on CKD classification, which I extended into NephroInsight AI, a browser-based research demonstration. The work exposed me to the full workflow of an applied ML project: inspecting dataset integrity, handling class imbalance, comparing model families with nested cross-validation, examining threshold-dependent trade-offs, and communicating model behaviour through SHAP-based summaries. I also developed a Streamlit interface and deployed it publicly so that the research workflow and its outputs could be explored interactively. An important lesson was the distinction between predictive model outputs and clinically meaningful risk estimates: because the dataset is described as synthetic and has not been independently clinically validated, I do not present the application as a diagnostic tool. I now want to strengthen my foundations in statistical learning, model evaluation, explainable AI and responsible deployment through graduate study in [programme name] at [university name].

Replace the bracketed programme details with a real, specific reason that connects the university's modules, faculty or research groups to your goals. Do not submit the paragraph unchanged to every university.

## 4. What to discuss in an MSc interview

Be ready to explain these points in your own words:

1. **Research question:** what classification task you explored, why the minority No-CKD class matters for evaluation, and what the dataset can and cannot establish.
2. **Data audit:** why PatientID and constant DoctorInCharge were excluded, what the 1,659 × 54 shape means, and why a SHA-256 check is an integrity check rather than evidence of data validity.
3. **Evaluation design:** the distinction between Stage 5's nested 5×3 comparison of 15 classifier families and Stage 6's exploratory 22-configuration threshold analysis.
4. **Operating-point trade-off:** why changing the decision threshold can improve minority-class recall while reducing precision or overall accuracy; do not describe it as improvement on every metric.
5. **Explainability:** what aggregate SHAP importance means, why raw-margin SHAP values are not probabilities or causal effects, and why global importance is not a local explanation for a new person.
6. **Product engineering:** how Streamlit, the saved pipeline, schema validation, model metadata and CSV download fit together.
7. **Limitations and next research:** the synthetic/educational dataset description, unknown label-generation process, absence of an independent clinical cohort, no prospective validation, and the need for external evaluation and calibration before any clinical risk estimate could be considered.

## 5. Suggested next research steps

- Identify a legally accessible, well-documented independent clinical dataset with clear label definitions and appropriate permissions.
- Predefine an external-validation protocol before examining outcomes.
- Evaluate discrimination, class-specific sensitivity/specificity, calibration and clinical utility using suitable methods and confidence intervals.
- Reassess calibration and thresholds only within an appropriate training/validation design.
- Seek supervisor, institutional ethics, privacy and regulatory guidance before using any real patient data or making clinical claims.

## 6. Claims to avoid

Do not write:
- "The website diagnoses kidney disease."
- "The model predicts a person's CKD chance with 98.6% accuracy."
- "The 1.4% No-CKD score means a 98.6% CKD probability."
- "The model is clinically validated."
- "The federated learning experiment used multiple hospitals."
- "SHAP proves a feature causes CKD."

A defensible description is: **"A research demonstration of ML-based CKD class assignment and explainability on a dataset described by its uploader as synthetic and educational."**
