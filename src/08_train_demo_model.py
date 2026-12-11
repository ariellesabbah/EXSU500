"""Step 8 - Train the demo SVM and package it for the web interface.

It reuses the SVM pipeline, grid and tuning function from 04_classical_ml.py (imported,
not copied), so the model is built the same way as the one scored in the study:
tune on the 5 CV folds of the train/validation set, then fit on all of it.
The screening threshold is the one frozen from cross-validation (read from
outputs/results/svm_cv_metrics.json), never re-chosen here.

Run from the project folder:
    python src/08_train_demo_model.py

Output (folder `demo/`, everything the web app needs):
    svm_demo.joblib, svm_feature_importance.csv, common.py, features.py, requirements.txt, examples/

To add example images (pick Case_IDs from the table this script prints):
    python src/08_train_demo_model.py --export-examples CASE_A CASE_B CASE_C
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from PIL import Image
from sklearn.base import clone

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from common import METADATA_CSV, RESULTS_DIR, ROOT, load_gray, load_mask, set_seed  # noqa: E402
from evaluate import load_table_with_splits  # noqa: E402
from features import _pixel_size_cm, load_features  # noqa: E402

DEMO_DIR = ROOT / "demo"

# 04_classical_ml.py starts with a digit, so it cannot be imported the usual way.
_spec = importlib.util.spec_from_file_location("classical", SRC / "04_classical_ml.py")
classical = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(classical)


def find_threshold(obj):
    """First numeric value whose key contains 'thresh', searched through nested dicts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "thresh" in str(k).lower() and isinstance(v, (int, float)):
                return float(v)
        for v in obj.values():
            t = find_threshold(v)
            if t is not None:
                return t
    return None


def frozen_threshold() -> float:
    path = RESULTS_DIR / "svm_cv_metrics.json"
    if not path.exists():
        found = sorted(p.name for p in RESULTS_DIR.glob("*svm*"))
        sys.exit(f"Cannot find {path}. Files with 'svm' in outputs/results: {found}")
    t = find_threshold(json.loads(path.read_text()))
    if t is None:
        sys.exit(f"No threshold found inside {path}. Open it and send me what it contains.")
    return t


def check_against_study(model, test, cols, threshold):
    """Compare with the saved test predictions to confirm this is the same model."""
    p = model.predict_proba(test[cols])[:, 1]
    y = test.label.values.astype(int)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    print(f"\nTest set at the frozen threshold {threshold:.4f}: "
          f"TP={tp} FN={fn} TN={tn} FP={fp} (sensitivity {tp/(tp+fn):.3f}, specificity {tn/(tn+fp):.3f})")
    ref = RESULTS_DIR / "svm_test.csv"
    if not ref.exists():
        print("(svm_test.csv not found, so nothing to compare with)")
        return p
    r = pd.read_csv(ref)
    print("svm_test.csv columns:", list(r.columns))
    prob_cols = [c for c in r.columns if "prob" in c.lower() or c.lower() in ("score", "pred", "p")]
    if "Case_ID" in r.columns and prob_cols:
        a = test[["Case_ID"]].assign(mine=p)
        a["Case_ID"] = a["Case_ID"].astype(str)
        r["Case_ID"] = r["Case_ID"].astype(str)
        m = a.merge(r[["Case_ID", prob_cols[0]]], on="Case_ID")
        if m.empty:
            print("Case_IDs in svm_test.csv do not match the test lesions; send me this output.")
            return p
        diff = float((m.mine - m[prob_cols[0]]).abs().max())
        print(f"Largest difference from the study's saved test probabilities: {diff:.2e} "
              f"({'MATCH - this is the same model' if diff < 1e-6 else 'DIFFERENT - do not use, send me this output'})")
    else:
        print("Could not tell which column holds the probabilities; send me the line above.")
    return p


def export_examples(case_ids):
    meta = pd.read_csv(METADATA_CSV)
    meta["Case_ID"] = meta["Case_ID"].astype(str)   # Case_IDs can be plain numbers
    meta = meta.set_index("Case_ID")
    out = DEMO_DIR / "examples"
    out.mkdir(parents=True, exist_ok=True)
    info = []
    for cid in map(str, case_ids):
        if cid not in meta.index:
            print(f"  {cid}: not in metadata.csv, skipped")
            continue
        r = meta.loc[cid]
        d = Path(r["image_dir"])
        img = load_gray(d / r["Image_filename"])
        mask = load_mask(d, r["Mask_tumor_filename"], img.shape)
        Image.fromarray(img).save(out / f"{cid}.png")
        Image.fromarray((mask * 255).astype(np.uint8)).save(out / f"{cid}_mask.png")
        info.append({"case": cid, "pixel_cm": _pixel_size_cm(r.get("Pixel_size"))})
        print(f"  {cid}: saved image and mask")
    (out / "examples.json").write_text(json.dumps(info, indent=2))


def main(example_ids):
    set_seed()
    data = load_table_with_splits(load_features())
    cols = [c for c in data.columns if c not in classical.DROP]
    tv, test = data[data.split == "trainval"], data[data.split == "test"]
    print(f"{len(cols)} features: {', '.join(cols)}")
    print(f"train/validation: {len(tv)} lesions, test: {len(test)} lesions")

    pipe, grid = classical.MODELS["svm"]
    best = classical.tune(pipe, grid, tv, cols)
    model = clone(pipe).set_params(**best).fit(tv[cols], tv.label)
    threshold = frozen_threshold()
    p = check_against_study(model, test, cols, threshold)

    DEMO_DIR.mkdir(exist_ok=True)
    lo, hi = tv[cols].quantile(0.01), tv[cols].quantile(0.99)
    joblib.dump({"model": model, "features": cols, "threshold": threshold, "best_params": best,
                 "range_lo": lo.to_dict(), "range_hi": hi.to_dict(),
                 "n_train": int(len(tv)), "sklearn_version": sklearn.__version__},
                DEMO_DIR / "svm_demo.joblib")
    for f in ("common.py", "features.py"):
        shutil.copy(SRC / f, DEMO_DIR / f)
    imp = RESULTS_DIR / "svm_feature_importance.csv"
    if imp.exists():
        shutil.copy(imp, DEMO_DIR / "svm_feature_importance.csv")
    (DEMO_DIR / "requirements.txt").write_text(
        f"streamlit>=1.50\nnumpy\npandas\nscipy\nscikit-learn=={sklearn.__version__}\n"
        "scikit-image\npillow\njoblib\n")
    print(f"\nSaved demo model and files to {DEMO_DIR}")

    # Test lesions, to pick demo examples (display only - nothing is tuned on this).
    tbl = test[["Case_ID", "label"]].assign(prob=p, flagged=(p >= threshold).astype(int))
    print("\nTest lesions (label 1 = malignant), sorted by predicted probability:")
    print(tbl.sort_values("prob").round(3).to_string(index=False))
    if example_ids:
        print("\nExporting examples:")
        export_examples(example_ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-examples", nargs="*", default=[], metavar="CASE_ID")
    main(ap.parse_args().export_examples)
