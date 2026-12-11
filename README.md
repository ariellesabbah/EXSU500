# EXSU500_group_3

Group: Arielle Sabbah, Yarden Aronson, Sasha Socolow, Altara Wiryadi

> **Course prototype for research and educational purposes. Not a medical device. Not for clinical use.**

## Problem

We develop and compare machine-learning models that predict whether a breast lesion on an ultrasound image is
benign or malignant.

**Why it matters.** Whether a lesion is diagnosed quickly and correctly decides what follow-up it gets and
whether it needs a biopsy. A model that estimates malignancy could support more consistent and efficient
image interpretation and help avoid unnecessary biopsies and their complications.

## Task type: binary image classification

- **Input:** one B-mode breast ultrasound image, plus the radiologist's outline (mask) of the lesion
- **Output:** probability of malignancy, and malignant vs benign at a pre-set threshold

## Dataset

**BrEaST-Lesions-USG**, from The Cancer Imaging Archive (TCIA), licensed CC BY 4.0. It has 256 images
from 256 women, collected in Poland from 2019 to 2022 on 4 scanner types. Every label was confirmed by
core-needle biopsy or follow-up. We use the 252 lesions (154 benign, 98 malignant) and exclude the 4 normal cases.

- Pawłowska, A., Ćwierz-Pieńkowska, A., Domalik, A., Jaguś, D., Kasprzak, P., Matkowski, R., Fura, Ł.,
  Nowicki, A., & Zolek, N. (2024). *A Curated Benchmark Dataset for Ultrasound Based Breast Lesion Analysis
  (Breast-Lesions-USG)* (Version 1) [Dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/9WKK-Q141
- Pawłowska, A., et al. (2024). Curated benchmark dataset for ultrasound based breast lesion analysis.
  *Scientific Data*, 11, 148. https://doi.org/10.1038/s41597-024-02984-z

## Models compared

1. **Baselines:** majority class; logistic regression on lesion size and depth/width ratio
2. **Classical ML:** random forest and SVM on 17 handcrafted shape, intensity and texture features
3. **Deep learning:** ImageNet-pretrained ResNet-18, fine-tuned on the lesion crop (3 seeds × 5 folds), with Grad-CAM

BI-RADS is never used as an input, because it is the radiologist's own malignancy judgement.

## Evaluation protocol

- The splits were fixed before any modelling (`data/processed/splits.csv`): a stratified **20% held-out
  test set** (51 lesions, 20 malignant) and **5 cross-validation folds** on the remaining 201. There is one
  image per patient, so the splits are patient-level.
- All tuning and model selection used cross-validation only. The test set was scored once, after every
  modelling decision was frozen.
- Metrics: AUROC and AUPRC, plus sensitivity and specificity at a threshold chosen on cross-validation for
  ≥ 90% sensitivity. All metrics have 95% bootstrap confidence intervals. For the CNN, we also report
  variability across seeds.
- Interpretability and calibration: permutation feature importance, Grad-CAM, reliability curves, and an
  error analysis by radiologist BI-RADS category.

## Results

### Held-out test set (n = 51; 20 malignant)

Point estimates with 95% bootstrap CIs. Thresholds were fixed on cross-validation (target sensitivity ≥ 0.90).
Full table: `outputs/results/comparison_test.md`.

| Model | AUROC | AUPRC | Sensitivity | Specificity |
|---|---|---|---|---|
| Majority class | 0.500 | 0.392 (0.255–0.529) | 1.00 | 0.00 |
| Logistic regression | 0.623 (0.457–0.781) | 0.515 (0.347–0.761) | 0.85 (0.68–1.00) | 0.23 (0.09–0.38) |
| Random forest | 0.798 (0.648–0.919) | 0.738 (0.539–0.921) | 0.85 (0.67–1.00) | 0.55 (0.36–0.72) |
| **SVM** | **0.815 (0.683–0.927)** | 0.701 (0.504–0.908) | **0.90 (0.75–1.00)** | 0.58 (0.40–0.75) |
| ResNet-18 (crop) | 0.808 (0.682–0.918) | 0.708 (0.506–0.892) | 0.80 (0.61–0.96) | 0.65 (0.47–0.81) |

On the test set, the SVM, ResNet-18 and random forest perform about the same: their confidence intervals
overlap widely. The SVM was the only model to reach its 90% sensitivity target, so it is the model used in
the demo and described in `MODEL_CARD.md`. All learned models scored lower on the test set than in
cross-validation, which is expected: the cross-validation estimates are slightly optimistic, because the
same folds were used to choose hyperparameters and the CNN's stopping epoch.

### Cross-validation (out-of-fold, n = 201)

Full table: `outputs/results/comparison_cv.md`.

| Model | AUROC | AUPRC | Sensitivity | Specificity |
|---|---|---|---|---|
| Majority class | 0.500 | 0.388 (0.323–0.463) | 1.00 | 0.00 |
| Logistic regression | 0.750 (0.684–0.816) | 0.655 (0.545–0.772) | 0.94 | 0.37 |
| Random forest | 0.825 (0.763–0.880) | 0.725 (0.616–0.838) | 0.91 | 0.44 |
| SVM | 0.834 (0.773–0.887) | 0.763 (0.664–0.858) | 0.92 | 0.52 |
| ResNet-18 (crop) | 0.858 (0.803–0.909) | 0.779 (0.682–0.869) | 0.92 | 0.59 |

### Error analysis (test set)

See `outputs/results/error_analysis_test.md`. Both of the SVM's missed cancers (one BI-RADS 4b, one 4c)
were also missed by ResNet-18, and neither model missed a BI-RADS 5 cancer. False positives clustered among
benign lesions that radiologists had also rated suspicious (BI-RADS 4a–5): both models flagged 9 of these 19.
Counts are descriptive only, given n = 51.

## Repository structure

```
├── README.md              this file
├── GETTING_STARTED.md     step-by-step guide for running everything
├── MODEL_CARD.md          model card for the SVM
├── LICENSE                MIT (code only)
├── requirements.txt       Python packages
├── data/
│   ├── raw/               the TCIA download goes here (git-ignored)
│   └── processed/
│       └── splits.csv     the fixed train/validation/test split (committed)
├── notebooks/
│   └── run_on_colab.ipynb runs the whole pipeline on Google Colab
├── reproduction/          independent reruns by team members
│   ├── srs_2026-11-16/    rerun report with paired bootstrap comparisons (SRS)
│   └── ya_colab/          rerun notes, executed notebook, Colab package versions (YA)
├── src/                   scripts, run in numbered order
│   ├── common.py          shared settings, image loading, metrics
│   ├── evaluate.py        shared cross-validation and test scoring
│   ├── features.py        handcrafted features
│   ├── 01_prepare_data.py
│   ├── 02_make_splits.py
│   ├── 03_baseline.py
│   ├── 04_classical_ml.py
│   ├── 05_cnn.py
│   ├── 06_compare_models.py
│   ├── 07_error_analysis.py
│   └── 08_train_demo_model.py  trains and packages the SVM for the demo
└── outputs/
    ├── results/           metric tables, predictions, error analysis (committed)
    └── figures/           ROC/PR, calibration, feature importance, Grad-CAM (committed)
```

## How to reproduce

1. Download the images and masks (.zip) and the clinical data (.xlsx) from https://doi.org/10.7937/9WKK-Q141,
   and unzip both into `data/raw/`.
2. Install the packages: `pip install -r requirements.txt` (Python 3.10+). On Colab, open
   `notebooks/run_on_colab.ipynb` instead.
3. Run the scripts in order:

```bash
python src/01_prepare_data.py      # checks files, prints dataset summary
python src/02_make_splits.py       # skipped if splits.csv already exists
python src/03_baseline.py
python src/04_classical_ml.py
python src/05_cnn.py --gradcam     # GPU recommended
python src/06_compare_models.py
python src/07_error_analysis.py    # error analysis on cross-validation predictions
```

To score the held-out test set, add `--final` to scripts 03–06. Then run
`python src/07_error_analysis.py --pred-pattern "{stem}_test.csv" --tag test`.
See `GETTING_STARTED.md` for details.

**Reproducibility check.** Each of the four team members independently re-ran the full pipeline on
Google Colab, following `GETTING_STARTED.md`. The baselines, random forest and SVM reproduced the
committed cross-validation results exactly. ResNet-18 varied from run to run: its cross-validation AUROC
ranged from 0.858 to 0.873 across reruns, with heavily overlapping CIs (see `outputs/comparison_cv_rerun.md` and the reports in `reproduction/`).
The likely causes are GPU non-determinism and differences in package versions. Because of this
variability, we do not treat any difference between ResNet-18 and the SVM as established.
The exact package versions from one Colab rerun are in `reproduction/ya_colab/requirements-colab-lock.txt`
(the PyTorch versions there are Colab GPU builds; use `requirements.txt` on other computers).

## Interface

Public demo of the SVM model: https://breast-ultrasound-svm-demo-67vzqhejajsg57th5akyjx.streamlit.app/

**Course prototype for research and educational purposes. Not a medical device. Not for clinical use.**

Demo source code: the Streamlit app and trained model are in https://github.com/bl33porg/breast-ultrasound-svm-demo (streamlit_app.py, svm_demo.joblib); the script that trains the demo model is src/08_train_demo_model.py.

The demo runs on Streamlit Community Cloud's free tier, which puts apps to sleep after 12 hours without
visitors. If you see "This app has gone to sleep", click "Yes, get this app back up!" and wait about a
minute. It then works normally.

- **Input:** a breast ultrasound image and a black-and-white mask of the lesion (white lesion on black, same
  size), or one of the three bundled examples from the BrEaST-Lesions-USG dataset. Optionally, the pixel size
  in cm per pixel. If this is omitted, the lesion's physical size is replaced by the training median.
- **Output:** the estimated probability of malignancy; whether it is above the decision threshold frozen
  during development (0.224); the outline used; the 17 measurements for the lesion; and the model's overall
  feature importance.
- **Limitations:** the app cannot check that the mask actually outlines the lesion, so always check the red
  outline. The model was trained on 201 lesions from one dataset, so results on other scanners or image
  crops are unreliable.


## Contributions (CRediT)

Role leads: **AS** data lead, **AW** modelling lead, **SRS** interface lead, **YA** writing lead.

- **Arielle Sabbah (AS):** Data curation (lead); Investigation (lead); Resources; Validation (equal);
  Writing – original draft (supporting); Writing – review & editing (equal).
- **Altara Wiryadi (AW):** Methodology (lead); Software (lead); Formal analysis (lead); Validation (equal);
  Writing – original draft (supporting); Writing – review & editing (equal).
- **Sasha Socolow (SRS):** Software (supporting: interactive demo); Formal analysis (supporting: error
  analysis); Visualization (lead); Validation (equal); Writing – original draft (supporting);
  Writing – review & editing (equal).
- **Yarden Aronson (YA):** Writing – original draft (lead); Writing – review & editing (lead); Visualization
  (supporting); Validation (equal).

## Use of generative AI

Claude (Anthropic) was used to draft starter code and documentation. All code, results and citations were
checked, modified where needed, and are understood by the team.

## Licence

- **Code:** MIT (see `LICENSE`).
- **Data:** BrEaST-Lesions-USG © the dataset authors, CC BY 4.0. The data are not redistributed here,
  except for case IDs and labels (`splits.csv`, prediction files) and the three example images bundled with
  the demo. If you use the data, cite both references in the Dataset section above.
