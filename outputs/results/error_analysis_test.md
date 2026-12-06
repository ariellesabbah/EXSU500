# Error analysis, held-out test set (n = 51: 20 malignant, 31 benign)

Held-out test set (51 lesions, 20 malignant), thresholds fixed from cross-validation.

The SVM's two missed cancers (one BI-RADS 4b, one 4c) were also missed by ResNet-18, which missed two further cancers (one 4b, one 4c)
False alarms concentrated among BI-RADS 4a–5 benign lesions (9 of 19 for both models; specificity 53%).
ResNet-18's four misses had probabilities of 0.15–0.27 against its 0.275 threshold, so the operating point is unstable at this sample size.
Counts are descriptive only (n = 51).

Predictions: final test predictions (`*_test.csv`). Thresholds: chosen on cross-validation for
sensitivity >= 90% (SVM 0.224, ResNet-18 0.275), never on the test set. Script: `src/07_error_analysis.py`.

## Confusion counts
- SVM: TP 18, FN 2, FP 13, TN 18 (sensitivity 0.90, specificity 0.58)
- ResNet-18: TP 16, FN 4, FP 11, TN 20 (sensitivity 0.80, specificity 0.65)

## Malignant lesions missed, by radiologist BI-RADS
| BI-RADS | ResNet-18 missed | SVM missed |
|---|---|---|
| 4b | 2 / 4 | 1 / 4 |
| 4c | 2 / 6 | 1 / 6 |
| 5 | 0 / 10 | 0 / 10 |

The SVM's two missed cancers (one BI-RADS 4b, one 4c) were also missed by ResNet-18, which missed two further cancers (one 4b, one 4c)

## Benign lesions flagged as malignant (false positives), by BI-RADS
| BI-RADS | ResNet-18 FP | SVM FP |
|---|---|---|
| 2 | 1 / 4 | 0 / 4 |
| 3 | 1 / 8 | 4 / 8 |
| 4a | 3 / 8 | 3 / 8 |
| 4b | 2 / 6 | 2 / 6 |
| 4c | 3 / 4 | 3 / 4 |
| 5 | 1 / 1 | 1 / 1 |

Within BI-RADS 4a-5 (19 benign lesions), both models flagged 9 (specificity 53%).
Among the 12 benign BI-RADS 2-3 lesions, the SVM flagged 4 and ResNet-18 flagged 2.

## Caveats
- 51 test lesions (20 malignant): counts are descriptive only, with no significance tests.
- One missed cancer changes sensitivity by 5 percentage points.
- Per-case files contain BI-RADS and age per lesion and are kept local, not committed.
