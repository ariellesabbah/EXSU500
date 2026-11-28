"""Error analysis for the SVM and ResNet-18 predictions.

For each model it reports, at the threshold chosen on cross-validation for sensitivity >= 90%:
the confusion counts, the missed cancers, and where false positives fall by radiologist-assigned
BI-RADS category. It also saves a figure of the missed cancers (ResNet-18) with the radiologist's
outline in red.

IMPORTANT: thresholds ALWAYS come from the cross-validation files (never from the predictions
being analysed), so running this on test predictions does not tune anything on the test set.

Run from the repository root.

  Cross-validation predictions (default):
      python src/07_error_analysis.py

  Final test predictions (replace the pattern with the real test file name; {stem} is filled in
  for each model: svm, cnn_resnet18_crop):
      python src/07_error_analysis.py --pred-pattern "{stem}_test_predictions.csv" --tag test

Options:
  --results       folder with the CV files (*_cv_metrics.json, *_oof.csv)   [outputs/results]
  --pred-dir      folder holding the predictions to analyse                  [same as --results]
  --pred-pattern  prediction file name, with {stem}                          [{stem}_oof.csv]
  --tag           label used in output file names                            [cv]

The per-case table it saves contains BI-RADS and age for each case: keep it local, do not commit.
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve

MODELS = {"SVM": "svm", "ResNet18": "cnn_resnet18_crop"}
RAW = "data/raw/BrEaST-Lesions_USG-images_and_masks"
META = "data/processed/metadata.csv"


def pick(cols, options, what):
    low = {c.lower().strip(): c for c in cols}
    for o in options:
        if o in low:
            return low[o]
    for o in options:
        for c in cols:
            if o in c.lower():
                return c
    raise SystemExit(f"Cannot find the {what} column. Columns are: {list(cols)}")


def load_predictions(path):
    raw = pd.read_csv(path)
    idc = pick(raw.columns, ["case_id", "caseid", "case", "id"], "case ID")
    lab = pick(raw.columns, ["label", "y_true", "target", "truth"], "label")
    prb = pick(raw.columns, ["prob", "proba", "p_malignant", "y_prob", "y_score", "score", "pred"], "probability")
    key = raw[idc].astype(str).str.lower().str.strip()
    df = pd.DataFrame({"label": raw[lab], "prob": raw[prb]}).groupby(key).agg(
        label=("label", "first"), prob=("prob", "mean"))
    if df["label"].dtype == object:
        df["label"] = df["label"].astype(str).str.lower().map(
            {"malignant": 1, "benign": 0, "1": 1, "0": 0})
    df["label"] = df["label"].astype(int)
    return df


def cv_threshold(results_dir, stem):
    """CV threshold for sensitivity >= 90%. Read from the CV metrics file, else recompute from the
    CV out-of-fold file. Never uses the predictions being analysed."""
    try:
        with open(f"{results_dir}/{stem}_cv_metrics.json") as f:
            js = json.load(f)

        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if "thresh" in k.lower() and isinstance(v, (int, float)):
                        yield float(v)
                    else:
                        yield from walk(v)

        vals = list(walk(js))
        if vals:
            return vals[0], "read from CV metrics json"
    except Exception as e:
        print(f"  (could not read CV metrics json: {e})")
    cv = load_predictions(f"{results_dir}/{stem}_oof.csv")
    _, tpr, thr = roc_curve(cv["label"], cv["prob"])
    return float(thr[np.where(tpr >= 0.90)[0][0]]), "recomputed from the CV out-of-fold file"


def analyse_model(name, stem, results_dir, pred_path, meta):
    df = load_predictions(pred_path)
    thr, how = cv_threshold(results_dir, stem)
    df["pred"] = (df["prob"] >= thr).astype(int)
    df["outcome"] = np.select(
        [(df.label == 1) & (df.pred == 1), (df.label == 1) & (df.pred == 0),
         (df.label == 0) & (df.pred == 1), (df.label == 0) & (df.pred == 0)],
        ["TP", "FN", "FP", "TN"], default="")
    counts = df["outcome"].value_counts()
    tp, fn, fp, tn = [int(counts.get(k, 0)) for k in ["TP", "FN", "FP", "TN"]]
    print(f"\n=== {name}: {len(df)} cases, threshold {thr:.3f} ({how}) ===")
    print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}   "
          f"sensitivity {tp / (tp + fn):.3f}  specificity {tn / (tn + fp):.3f}")
    df = df.join(meta[["BIRADS", "Verification", "Age", "Pixel_size", "mask_px"]])

    print("\nMissed cancers (false negatives), lowest predicted probability first:")
    print(df[df.outcome == "FN"][["prob", "BIRADS", "Verification", "Age", "mask_px"]]
          .sort_values("prob").round(3).to_string())
    print("\nBenign lesions by BI-RADS and outcome:")
    print(pd.crosstab(df[df.label == 0]["BIRADS"], df[df.label == 0]["outcome"]))
    print("\nMalignant lesions by BI-RADS and outcome:")
    print(pd.crosstab(df[df.label == 1]["BIRADS"], df[df.label == 1]["outcome"]))

    sub = df[df["BIRADS"].astype(str).str.lower().isin(["4a", "4b", "4c", "5"]) & (df.label == 0)]
    if len(sub):
        print(f"\nSpecificity within BI-RADS 4a-5: {(sub.outcome == 'TN').sum()}/{len(sub)} "
              f"({(sub.outcome == 'TN').mean():.0%})")
    return df


def plot_missed(df, meta, out_png, max_cases=8):
    keys = list(df.index[df.outcome == "FN"])[:max_cases]
    if not keys:
        print("no false negatives to draw")
        return
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, k in zip(axes.ravel(), keys):
        try:
            img = Image.open(os.path.join(RAW, meta.loc[k, "Image_filename"])).convert("L")
            ax.imshow(img, cmap="gray")
            mask = Image.open(os.path.join(RAW, meta.loc[k, "Mask_tumor_filename"])).convert("L").resize(img.size)
            ax.contour(np.array(mask) > 0, levels=[0.5], colors="red", linewidths=1)
        except Exception as e:
            print(f"could not draw {k}: {e}")
        ax.set_title(f"{k}  p={df.loc[k, 'prob']:.2f}  BI-RADS {meta.loc[k, 'BIRADS']}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--pred-dir", default=None)
    ap.add_argument("--pred-pattern", default="{stem}_oof.csv")
    ap.add_argument("--tag", default="cv")
    args = ap.parse_args()
    results_dir = args.results.rstrip("/")
    pred_dir = (args.pred_dir or results_dir).rstrip("/")

    meta = pd.read_csv(META)
    meta["key"] = meta["Case_ID"].astype(str).str.lower().str.strip()
    meta = meta.set_index("key")

    errors = {}
    for name, stem in MODELS.items():
        pred_path = f"{pred_dir}/{args.pred_pattern.format(stem=stem)}"
        if not os.path.exists(pred_path):
            raise SystemExit(f"Prediction file not found: {pred_path}\n"
                             f"Files in {pred_dir}: {sorted(os.listdir(pred_dir))}")
        errors[name] = analyse_model(name, stem, results_dir, pred_path, meta)

    fn = {m: set(d.index[d.outcome == "FN"]) for m, d in errors.items()}
    a, b = list(fn)
    print(f"\nFalse negatives: {a} {len(fn[a])}, {b} {len(fn[b])}, missed by both {len(fn[a] & fn[b])}")

    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/results", exist_ok=True)
    plot_missed(errors["ResNet18"], meta, f"outputs/figures/missed_cancers_{args.tag}.png")
    out_csv = f"outputs/results/error_analysis_{args.tag}.csv"
    pd.concat(errors, names=["model", "case"]).to_csv(out_csv)
    print(f"saved {out_csv} (BI-RADS/age per case: keep local, do not commit)")


if __name__ == "__main__":
    main()
