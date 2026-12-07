from pathlib import Path
import textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent / 'reference_figures'
OUT.mkdir(parents=True, exist_ok=True)
NAVY = '#17324D'
EDGE = '#667F91'
PALETTE = {
    'blue': ('#E8F1F8', '#3C6E91'),
    'purple': ('#F0EAF6', '#765B92'),
    'green': ('#EAF3ED', '#558068'),
    'amber': ('#F8F0E4', '#AD7D35'),
    'gray': ('#F2F5F7', '#667989'),
    'white': ('#FBFCFD', '#788995'),
}


def add_box(ax, x, y, w, h, title, body, fill, edge, title_fs=10.5, body_fs=8.2,
            wrap_chars=82, body_y_pad=0.26, title_y_pad=0.24, line_spacing=1.23):
    patch = FancyBboxPatch((x, y), w, h,
        boxstyle='round,pad=0.025,rounding_size=0.12',
        linewidth=1.4, edgecolor=edge, facecolor=fill, zorder=2)
    ax.add_patch(patch)
    ax.text(x+w/2, y+h-title_y_pad, title, ha='center', va='top',
            fontsize=title_fs, fontweight='bold', color=NAVY, zorder=3)
    # Preserve deliberate line breaks and wrap each logical line independently.
    wrapped = []
    for para in body.split('\n'):
        if not para:
            wrapped.append('')
        else:
            wrapped.extend(textwrap.wrap(para, width=wrap_chars, break_long_words=False,
                                         break_on_hyphens=False))
    ax.text(x+0.22, y+h-title_y_pad-0.31, '\n'.join(wrapped), ha='left', va='top',
            fontsize=body_fs, color='#263746', linespacing=line_spacing, zorder=3)
    return patch


def add_arrow(ax, start, end, lw=1.2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=12,
                                 linewidth=lw, color=EDGE, zorder=1))

# Figure 1: work streams and actual methods, arranged so the text does not collide.
fig, ax = plt.subplots(figsize=(16, 11.5), dpi=240)
ax.set_xlim(0, 16); ax.set_ylim(0, 11.5); ax.axis('off')
ax.text(8, 11.15, 'Study workflow and implemented analysis streams', ha='center', va='center',
        fontsize=18, fontweight='bold', color=NAVY)
add_box(ax, 3.1, 10.12, 9.8, 0.72, 'PRIMARY INPUT DATASET',
        '1,659 records × 54 columns  |  1,524 CKD / 135 No-CKD  |  uploader-described synthetic/educational dataset',
        *PALETTE['blue'], title_fs=10.2, body_fs=8.5, wrap_chars=110, title_y_pad=0.17)
add_arrow(ax, (8, 10.10), (8, 9.82))
add_box(ax, 2.0, 8.95, 12.0, 0.78, 'STAGE 3B — DATA INTEGRITY AND RECORD-ORDER AUDIT',
        'Check file dimensions, SHA-256 checksum, target coding, missing values, duplicates, constant fields and PatientID ordering; exclude PatientID and constant DoctorInCharge → 51 eligible predictors',
        *PALETTE['gray'], title_fs=10.0, body_fs=8.1, wrap_chars=132, title_y_pad=0.18)
add_arrow(ax, (8, 8.93), (8, 8.64))
add_box(ax, 3.1, 7.66, 9.8, 0.84, 'FOLD-CONTAINED PREPROCESSING',
        'Numeric: median imputation + StandardScaler  |  Categorical: most-frequent imputation + OneHotEncoder  |  Fit on training folds only',
        *PALETTE['white'], title_fs=10.0, body_fs=8.0, wrap_chars=115, title_y_pad=0.17)
add_arrow(ax, (8, 7.64), (8, 7.40))
# central branching connector to the analysis streams
ax.plot([8, 8], [7.40, 7.20], color=EDGE, lw=1.2, zorder=1)
ax.plot([4.0, 12.0], [7.20, 7.20], color=EDGE, lw=1.2, zorder=1)
for cx in (4.0, 12.0):
    add_arrow(ax, (cx, 7.20), (cx, 7.02))

card_w, card_h = 7.25, 2.25
add_box(ax, 0.35, 4.53, card_w, card_h, 'STAGES 5–6 — CLASSIFICATION AND IMBALANCE',
        'Stage 5: 15 classifiers — Logistic Regression, LDA, KNN, SVM, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost, Balanced Random Forest, EasyEnsemble and Gaussian NB.\n5 outer × 3 inner stratified CV; inner selection by No-CKD average precision.\nStage 6: 22 model/imbalance configurations; inner-fold threshold selection.',
        *PALETTE['blue'], title_fs=10.0, body_fs=7.8, wrap_chars=91, title_y_pad=0.20, line_spacing=1.16)
add_box(ax, 8.4, 4.53, card_w, card_h, 'STAGES 7–8 — FEATURE SELECTION AND XAI',
        'Feature selection within outer folds: L1-regularised Logistic Regression, recursive feature elimination (RFE) and Boruta.\nCross-fitted TreeSHAP on Full-XGBoost and Boruta-XGBoost.\nRepeated LIME explanations on 20 out-of-fold cases; SHAP/LIME agreement assessed by feature-set overlap.',
        *PALETTE['purple'], title_fs=10.0, body_fs=7.9, wrap_chars=91, title_y_pad=0.20, line_spacing=1.18)
add_arrow(ax, (4.0, 4.50), (4.0, 4.25)); add_arrow(ax, (12.0, 4.50), (12.0, 4.25))
add_box(ax, 0.35, 1.95, card_w, card_h, 'STAGE 9 — SUPPLEMENTARY FEDERATED SIMULATION',
        'Four simulated clients created by partitioning the same dataset.\nFedAvg, FedProx and FedNova compared under IID and Dirichlet label-skew (α = 0.5), against a centralized MLP baseline.\nNo independent hospitals, secure aggregation or formal differential-privacy protocol.',
        *PALETTE['green'], title_fs=9.6, body_fs=7.9, wrap_chars=91, title_y_pad=0.20, line_spacing=1.18)
add_box(ax, 8.4, 1.95, card_w, card_h, 'STAGE 12 — FEATURE PANELS AND RECORD-ORDER TEST',
        'Five panels: Core-8; Core-8 + Edema; Core-8 + 9 additional variables; all 51 predictors; non-laboratory 35.\nBalanced Logistic Regression, weighted XGBoost and weighted LightGBM; 5 repeats × 5 folds, threshold 0.50, no tuning or resampling.\nSeparate PatientID-ordered 80/20 stress test.',
        *PALETTE['amber'], title_fs=9.6, body_fs=7.9, wrap_chars=91, title_y_pad=0.20, line_spacing=1.18)
# Connector between upper and lower cards, indicating paired work streams without crossing text.
for cx in (4.0, 12.0):
    ax.plot([cx, cx], [4.51, 4.34], color=EDGE, lw=1.0, zorder=1)
    add_arrow(ax, (cx, 2.0), (cx, 1.72))
ax.plot([4.0, 12.0], [1.72, 1.72], color=EDGE, lw=1.0, zorder=1)
add_arrow(ax, (8.0, 1.72), (8.0, 1.48))
add_box(ax, 1.2, 0.35, 13.6, 1.05, 'EVIDENCE SYNTHESIS — KEEP ANALYSIS PROTOCOLS SEPARATE',
        'Report accuracy, No-CKD precision/recall, macro-F1, balanced accuracy, MCC, average precision, ROC-AUC and Brier score, alongside feature-selection stability, explanation stability, FL findings and record-order sensitivity. Do not pool the distinct stages into one leaderboard.',
        '#E9EEF2', '#435E72', title_fs=10.0, body_fs=8.0, wrap_chars=150, title_y_pad=0.20)
fig.savefig(OUT/'Figure1_Study_Workflow.png', bbox_inches='tight', facecolor='white')
fig.savefig(OUT/'Figure1_Study_Workflow.svg', bbox_inches='tight', facecolor='white')
plt.close(fig)

# Figure 2: three full-width protocol panels for clear print-scale reading.
fig, ax = plt.subplots(figsize=(16, 8.5), dpi=300)
ax.set_xlim(0, 16); ax.set_ylim(0, 8.5); ax.axis('off')
ax.text(8, 8.16, 'Evaluation protocols used in the study', ha='center', va='center',
        fontsize=26, fontweight='bold', color=NAVY)

def full_width_panel(y, h, title, body, fill, edge):
    patch = FancyBboxPatch((0.55, y), 14.9, h,
        boxstyle='round,pad=0.04,rounding_size=0.12',
        linewidth=1.5, edgecolor=edge, facecolor=fill, zorder=2)
    ax.add_patch(patch)
    ax.text(8, y+h-0.16, title, ha='center', va='top',
            fontsize=16.5, fontweight='bold', color=NAVY, zorder=3)
    ax.text(0.88, y+h-0.43, body, ha='left', va='top',
            fontsize=12.5, color='#263746', linespacing=1.12, zorder=3)

# Audited input shared by all three protocols.
patch = FancyBboxPatch((2.6, 7.30), 10.8, 0.60,
    boxstyle='round,pad=0.03,rounding_size=0.10',
    linewidth=1.4, edgecolor=PALETTE['blue'][1], facecolor=PALETTE['blue'][0], zorder=2)
ax.add_patch(patch)
ax.text(8, 7.64, 'COMMON AUDITED INPUT', ha='center', va='center',
        fontsize=17.5, fontweight='bold', color=NAVY, zorder=3)
ax.text(8, 7.39, '1,659 records  |  51 eligible predictors  |  PatientID excluded from model features',
        ha='center', va='center', fontsize=13.6, color='#263746', zorder=3)

full_width_panel(5.68, 1.26, 'A. STAGES 5–6 — NESTED STRATIFIED CROSS-VALIDATION',
    'Nested CV: 5 outer folds and 3 inner folds; outer test stays outside selection.\n'
    'Stage 5: 15 classifiers selected by inner-fold No-CKD average precision.\n'
    'Stage 6: 22 model/imbalance settings; threshold by Youden J on inner-fold OOF scores.',
    PALETTE['blue'][0], PALETTE['blue'][1])
full_width_panel(4.19, 1.26, 'B. STAGE 12 — REPEATED MATCHED CROSS-VALIDATION',
    'Five folds × five repeats = 25 matched train/test splits across five feature panels and three fixed classifiers.\n'
    'Threshold 0.50; no resampling or tuning. Folds overlap, so the results are descriptive, not independent.',
    PALETTE['green'][0], PALETTE['green'][1])
full_width_panel(2.70, 1.26, 'C. PATIENTID-ORDERED STRESS TEST',
    'Rows sorted by PatientID (not time). Training: first 80% (1,327 records; 71 No-CKD, 5.35%).\n'
    'Holdout: final 20% (332 records; 64 No-CKD, 19.28%). Record-order sensitivity only; not temporal or external validation.',
    PALETTE['amber'][0], PALETTE['amber'][1])

patch = FancyBboxPatch((0.8, 0.55), 14.4, 1.28,
    boxstyle='round,pad=0.04,rounding_size=0.10',
    linewidth=1.3, edgecolor='#758594', facecolor='#F2F4F6', zorder=2)
ax.add_patch(patch)
ax.text(8, 1.55, 'INTERPRETATION RULE: DO NOT POOL THESE PROTOCOLS INTO ONE MODEL RANKING',
        ha='center', va='center', fontsize=15.5, fontweight='bold', color=NAVY, zorder=3)
ax.text(1.10, 1.05,
    'Nested CV evaluates model selection; repeated CV compares predefined feature panels.\n'
    'The PatientID-order holdout probes record-order sensitivity; each protocol has a different design.',
    ha='left', va='center', fontsize=12.5, color='#263746', linespacing=1.15, zorder=3)
fig.savefig(OUT/'Figure2_Evaluation_Designs.png', bbox_inches='tight', facecolor='white')
fig.savefig(OUT/'Figure2_Evaluation_Designs.svg', bbox_inches='tight', facecolor='white')
plt.close(fig)
print('Wrote Figure1_Study_Workflow and stacked Figure2_Evaluation_Designs (PNG + SVG)')
