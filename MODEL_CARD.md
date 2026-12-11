# Model card: SVM on handcrafted lesion features

> Course prototype for research and educational purposes. Not a medical device. Not for clinical use.

## Model details
- **Type:** support vector machine with an RBF kernel, class-balanced weights and standardised inputs.
  Probabilities are calibrated with `CalibratedClassifierCV`. Hyperparameters were chosen by grid search
  on the 5 cross-validation folds (`src/04_classical_ml.py`).
- **Inputs:** 17 handcrafted features computed from the image and the radiologist's lesion outline
  (`src/features.py`):
  - shape: size, depth/width ratio, circularity, solidity
  - intensity: echogenicity, contrast with surrounding tissue, posterior shadowing
  - texture: GLCM statistics
- **Output:** probability of malignancy, plus malignant vs benign at a fixed threshold of **0.224**. This
  threshold was chosen on cross-validation to reach ≥ 90% sensitivity.
- **Why this model:** on the held-out test set, the SVM, ResNet-18 and random forest had overlapping
  AUROC confidence intervals. The SVM was the only model that met its sensitivity target, it gave the same
  results in every rerun, and it is simple enough to explain and to deploy in the demo.
- **Developed by:** EXSU 500 Group 3 (A. Sabbah, Y. Aronson, S. Socolow, A. Wiryadi), McGill University, 2026.
  Code: MIT licence.

## Intended use
Research and teaching: estimating the probability that a breast lesion on a single B-mode ultrasound
image is malignant, given the radiologist's outline of the lesion. Not intended for screening,
diagnosis or any patient-care decision.

## Training data
BrEaST-Lesions-USG (TCIA, CC BY 4.0): 252 lesions from 252 women (154 benign, 98 malignant), collected
in Poland from 2019 to 2022 on 4 scanner types. Labels were confirmed by core-needle biopsy or follow-up.
The 4 normal cases were excluded. The model was developed on 201 lesions (5-fold cross-validation).

## Evaluation data
A stratified held-out test set of **51 lesions (20 malignant)** from the same dataset. It was scored once,
after all modelling decisions were fixed.

## Metrics (held-out test, 95% bootstrap CI)
| AUROC | AUPRC | Sensitivity | Specificity | PPV | NPV | Brier | Threshold |
|---|---|---|---|---|---|---|---|
| 0.815 (0.683–0.927) | 0.701 (0.504–0.908) | 0.90 (0.75–1.00) | 0.58 (0.40–0.75) | 0.58 (0.41–0.75) | 0.90 (0.75–1.00) | 0.173 | 0.224 |

Confusion counts: TP 18, FN 2, FP 13, TN 18. In cross-validation (n = 201), AUROC was 0.834 (0.773–0.887).

**Most influential features** (permutation importance, drop in AUROC): depth/width ratio, lesion area,
solidity, intensity kurtosis and circularity. These are mostly shape features, which matches the BI-RADS
shape and margin descriptors that radiologists use.

## Known limitations
- Small, single-country dataset (one test set of 51 lesions, so the CIs are wide), with no external validation.
- Requires a manual lesion outline. Performance with automatic or rough outlines is unknown.
- Uses one image per lesion, whereas real exams use several views.
- The physical lesion size needs the pixel spacing. When this is missing, the demo substitutes the
  training median, which removes one of the strongest features.
- **Error analysis** (`outputs/results/error_analysis_test.md`):
  - Both missed cancers were BI-RADS 4b/4c, and no BI-RADS 5 cancer was missed.
  - False positives concentrate in benign lesions that radiologists also rated suspicious (BI-RADS 4a–5:
    9 of 19 flagged). This means the model adds little where it would matter most.
  - 4 of the 12 benign BI-RADS 2–3 lesions were also flagged.

## Populations and settings where it should not be used
- Any clinical decision, including deciding whether to biopsy.
- Men, patients under 18, lesions in implants or the axilla, and scanners or settings not represented in training.
- Images with measurement markers, Doppler overlays or burned-in text.
