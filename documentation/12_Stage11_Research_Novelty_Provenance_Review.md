# Stage 11 — Research Novelty & Dataset Provenance Review

**Review date:** 27 November 2026  
**Primary dataset:** Rabie El Kharoua, *Chronic Kidney Disease Dataset Analysis* (Kaggle), 1,659 rows × 54 columns.  
**Purpose:** Decide what can honestly be claimed in a paper based on the completed Stage 5–10 evidence.  
**This is a desk-review deliverable, not a Colab notebook. No code cells or model retraining are required.**

---

## 1. Executive decision

The current study should **not** be presented as a new clinical CKD prediction system or as the first integrated ML–XAI–FL framework. Multiple papers published before 27 November 2026 already use this exact Kaggle dataset and overlap with important parts of the current pipeline.

A more defensible direction is a **critical methodological reliability and reproducibility evaluation of a highly imbalanced, uploader-described synthetic CKD dataset**. The manuscript should focus on how reported conclusions depend on class imbalance, threshold choice, identifier order, feature-group selection, feature-selection stability, and explanation stability.

This reframing does not guarantee publication. It changes the paper from a claimed clinical prediction contribution to a transparent dataset/model-reliability study. A data-science, applied ML, or health-informatics venue may be more appropriate than a journal expecting clinical cohort validation.

## 2. Dataset provenance: correct wording

The Kaggle dataset description copied by the research team states that the 1,659-record dataset is **synthetic and generated for educational purposes**. It also states that the dataset is provided without guarantees and that provider details would be shared later.

Therefore, manuscript wording should be:

> “We analysed a Kaggle-hosted dataset that its uploader describes as synthetic and generated for educational purposes. The publicly available description does not provide enough independently verifiable detail about the data-generation procedure or the rule used to assign the `Diagnosis` label.”

Do **not** call these 1,659 observations real patients, a clinical cohort, prospective patient records, or external clinical validation. Do not infer the exact synthetic generator, source population, or target-generation formula from the CSV alone.

The prior Stage 10 report used the cautious phrase “Kaggle-hosted dataset with unverified provenance.” That phrase remains partly correct, but it should be refined: the uploader's synthetic/educational claim is documented in the supplied Kaggle description; the generator and label-generation mechanism are still unverified.

## 3. Existing literature using the same Kaggle dataset

The following papers were located in publisher/PubMed sources and checked on 27 November 2026.

### 3.1 Memon et al., Scientific Reports (published 10 June 2026)

**Title:** *Enhancing healthcare explainability through multiobjective counterfactual explanations*  
**DOI:** 10.1038/s41598-026-55622-6  
**Source:** https://www.nature.com/articles/s41598-026-55622-6

The paper reports using the CKD dataset with **1,659 instances and 54 features**. It removes `PatientID` and `DoctorInCharge`, reports the strongly imbalanced minority class at approximately 8%, uses Boruta feature selection, and evaluates imbalance-handling approaches and threshold adjustment. Its Boruta subset includes `SystolicBP`, `FastingBloodSugar`, `SerumCreatinine`, `BUNLevels`, `GFR`, `ProteinInUrine`, `MuscleCramps`, and `Itching`—a feature set that substantially overlaps with the current Stage 7 findings. Its primary novel element is multiobjective counterfactual explanation using NSGA-II, compared with DiCE, with an initial nephrologist review.

**Overlap with our work:** exact dataset size/schema, identifier exclusions, severe class imbalance, Boruta, kidney biomarkers and symptoms, threshold trade-offs, and explainability. A generic “Boruta + CKD + imbalanced ML + XAI” contribution is therefore not novel on this dataset.

### 3.2 Al-Momany et al., Diagnostics (published 26 June 2026)

**Title:** *Predicting Chronic Kidney Disease from Biomarkers: An Explainable Machine Learning Approach*  
**DOI:** 10.3390/diagnostics16132000  
**Source:** https://www.mdpi.com/2075-4418/16/13/2000  
**PubMed:** https://pubmed.ncbi.nlm.nih.gov/42449783/

This paper explicitly identifies its second dataset as the same Kaggle CKD dataset, with **1,659 samples, 51 predictors, 1,524 class-1 and 135 class-0 records**. It reports comparison of ten classifiers, imbalance handling, stratified 10-fold cross-validation with out-of-fold predictions, threshold selection using Youden's J, SHAP and LIME. It reports near-ceiling LightGBM results on the Kaggle dataset.

**Overlap with our work:** same 1,659-record, 51-predictor dataset; many of the same models; class-imbalance handling; threshold selection; OOF/CV evaluation; SHAP and LIME. This is a particularly close methodological overlap. Our nested 5×3 evaluation, 15-model set, RFE/L1/Boruta stability, PatientID-order sensitivity, and simulated FL are differentiating analyses, but merely listing these components does not automatically establish a strong new contribution.

### 3.3 Mumu et al., PLOS ONE (published 5 November 2026)

**Title:** *An explainable machine learning framework for cross-dataset chronic kidney disease risk prediction using hybrid data balancing*  
**DOI:** 10.1371/journal.pone.0362320  
**Source:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0362320  
**PubMed:** https://pubmed.ncbi.nlm.nih.gov/42986869/

This paper uses the UCI CKD Risk Factor Prediction dataset as a source dataset and the same 1,659-record Kaggle dataset as the target dataset. It reports target-domain adaptation using 10% of the Kaggle data and a 90% blind target holdout, multiple balancing strategies, classifiers, and SHAP/LIME. The authors report that specificity for the No-CKD class was low despite high accuracy, and explicitly characterize the findings as exploratory rather than clinically deployable.

**Overlap with our work:** same Kaggle dataset, class imbalance, multiple classifiers, explainability, and a cross-dataset/target-adaptation design. Our UCI Stage 2/3 experiments should not be described as a new cross-dataset validation contribution without a careful comparison to this article; we are not using their exact target-adaptation design as a confirmatory test.

### 3.4 Pulakhandam et al., Journal of Investigative Medicine (first online 7 November 2025)

**Title:** *AI-powered chronic kidney disease detection integrating TabNet and LSTM for precision diagnosis*  
**DOI:** 10.1177/10815589251398948  
**Source:** https://journals.sagepub.com/doi/10.1177/10815589251398948

The article's data-availability statement points to the same Kaggle URL. Its described approach combines expectation-maximization imputation, one-class SVM outlier removal, PCA, TabNet and LSTM. The data-availability statement labels the dataset “Environmental Sensor Telemetry Data” while linking to the CKD Kaggle page; this metadata inconsistency should be noted and the full text/source use should be verified before making a detailed claim about its exact feature set.

**Overlap with our work:** reuse of the same Kaggle source and CKD classification framing, but a different model pipeline.

---

## 4. Novelty verdict

### Claims we should NOT make

- “The first ML framework for CKD classification using this dataset.”
- “The first use of SHAP/LIME on this dataset.”
- “The first imbalance-aware comparison on this dataset.”
- “A clinically validated CKD diagnostic or early-detection model.”
- “A real hospital federated-learning system” or “privacy-preserving FL.”
- “A future CKD risk/progression predictor.”

### Differentiating analyses that our existing work may support

1. **Identifier-order sensitivity:** a strong association between PatientID decile and target prevalence, with a final-decile No-CKD rate of 31.33% versus 5.56% in the first nine deciles. Report this as an *identifier-order association* and a sensitivity concern, not temporal drift, because PatientID is not documented as a timestamp.
2. **Minority-class operating trade-offs:** Stage 5/6 show that AP, balanced accuracy, No-CKD recall, precision, MCC, and threshold choice can favor different models/policies. The tuned threshold raises No-CKD recall but markedly lowers its precision and MCC; this is a trade-off, not an unqualified improvement.
3. **Feature-selection reproducibility:** Stage 7 compares L1, RFE, and Boruta across outer folds, including selection stability. However, Boruta feature results substantially overlap with Memon et al.; novelty must rest on the reliability audit and not simply the selected variables.
4. **Explanation stability and agreement:** Stage 8 evaluates fold-level SHAP stability and repeated LIME/SHAP–LIME agreement. Interpret the Boruta-LIME overlap carefully because the selected feature set is small relative to LIME's requested explanation count and only a small number of local cases were used.
5. **Negative FL simulation result:** Stage 9 shows the centralized MLP outperforming the simulated FL configurations. This can be transparently reported as a limited proof-of-concept/negative result, but is not by itself a strong FL contribution.

## 5. Recommended paper framing

### Recommended working title

**“Beyond Accuracy: A Reliability and Explainability Audit of Imbalanced CKD Classification on an Uploader-Described Synthetic Dataset”**

Alternative shorter title:

**“Reliability Auditing of Imbalanced CKD Classification on Synthetic Tabular Data”**

### Recommended study objective

“To examine how identifier ordering, class-imbalance treatment, decision-threshold selection, feature-set composition, feature-selection stability, and post-hoc explanation stability affect the interpretation of machine-learning results on a Kaggle-hosted dataset described by its uploader as synthetic and educational.”

### Proposed research questions

- **RQ1:** How does the observed PatientID ordering relate to the target distribution, and how sensitive are model results to a PatientID-ordered holdout compared with random stratified evaluation?
- **RQ2:** How do imbalance handling and threshold selection alter the trade-off between No-CKD recall, No-CKD precision, balanced accuracy, MCC, and probability quality?
- **RQ3:** How stable are selected features across folds, and how does feature-group restriction affect minority-class performance?
- **RQ4:** How consistent are SHAP and LIME explanations across folds and repeated local perturbations?
- **RQ5 (supplementary):** In a single-dataset simulation, how do FedAvg, FedProx, and FedNova compare with a centralized MLP baseline under IID and label-skewed partitions?

These questions describe analyses already carried out. Do not imply that they are independent external validation or clinical prediction questions.

## 6. Critical corrections to manuscript wording

| Avoid | Use instead |
|---|---|
| “1,659 CKD patients” | “1,659 synthetic tabular records, as described by the dataset uploader” |
| “real-world clinical cohort” | “Kaggle-hosted educational synthetic dataset” |
| “early CKD detection” | “classification of the supplied `Diagnosis` label” |
| “future CKD risk prediction” | “cross-sectional label classification” |
| “external validation” for ID-ordered split | “identifier-order sensitivity / stress test” |
| “federated hospitals” | “simulated clients partitioned from one dataset” |
| “privacy-preserving FL” | Do not claim; no formal privacy method was implemented |
| “causal CKD biomarkers” | “features contributing to model predictions” |

The label definition should be reported using the dataset's documented mapping: original `Diagnosis` 0 = No-CKD and 1 = CKD, provided that the exact CSV/data-card mapping used by the team is archived with the paper.

## 7. Recommended next action before manuscript drafting

No further broad model-training notebook should be run at this point. The highest-value next step is a **targeted author/supervisor decision** on whether the paper should be positioned as a synthetic-data reliability audit rather than a clinical CKD prediction paper.

Before locking that decision, archive:

- The exact Kaggle data-card text that says “synthetic” and “for educational purposes,” including access date and dataset version.
- Any available owner-provided data dictionary, generator description, and target-label construction rule. If unavailable, state this explicitly.
- The exact original CSV checksum and the executed Stage 5–9 notebooks/outputs.
- The comparison table above in Related Work, with careful discussion of the three 2026 papers that use the same data.

If the supervisor requires a clinically meaningful CKD prediction paper, the current synthetic dataset alone is insufficient for that claim. A verified real clinical cohort with a clearly defined CKD target and permission/licensing to use it would be needed. BD-KDD should not be called CKD-specific external validation unless its outcome definition is independently verified.

## 8. References checked

1. Memon SA, Ebrahimi A, Kampmann JD, et al. *Enhancing healthcare explainability through multiobjective counterfactual explanations.* Scientific Reports. 2026;16:26409. Published 10 June 2026. https://doi.org/10.1038/s41598-026-55622-6
2. Al-Momany A, Almomani O, Almomani EY. *Predicting Chronic Kidney Disease from Biomarkers: An Explainable Machine Learning Approach.* Diagnostics. 2026;16(13):2000. Published 26 June 2026. https://doi.org/10.3390/diagnostics16132000
3. Mumu JT, Hossain I, Tanvir Anzum KM. *An explainable machine learning framework for cross-dataset chronic kidney disease risk prediction using hybrid data balancing.* PLOS ONE. 2026;21(11):e0362320. Published 5 November 2026. https://doi.org/10.1371/journal.pone.0362320
4. Pulakhandam W, Vallu VR, et al. *AI-powered chronic kidney disease detection integrating TabNet and LSTM for precision diagnosis.* Journal of Investigative Medicine. First published online 7 November 2025. https://doi.org/10.1177/10815589251398948

---

**Stage 11 status:** Literature and novelty review completed as a desk review. **No Colab notebook needs to be run for this stage.**
