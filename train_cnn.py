"""Train and evaluate OUR model (ResNet18 + clinical fusion) on the Heartbeat 2T data.

Run from the Heartbeat folder (first run needs internet once, to get the ImageNet weights):

    python train_cnn.py                 # full run, about 10-20 minutes on a normal CPU
    python train_cnn.py --epochs 5      # quick try
    python train_cnn.py --no-pretrained # no download (random backbone, only for testing the code)

Data use
  * dataset/2T/cross_val  -> training + validation: 5-fold cross-validation, split by PATIENT
                             (no patient is ever in training and validation together)
  * dataset/2T/test       -> held out, used only once for the final numbers

Output folder: own_model_results/
  data_summary.json  metrics.json  heads.pt  backbone.pt  features_*.npz
  test_predictions.csv  cv_predictions.csv  roc_curve.png  confusion_matrix.png
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import own_model as om

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ["sensitivity", "specificity", "ppv", "auroc", "f1"]


# --------------------------------------------------------------------------- metrics (numpy only)
def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc_points(y, s):
    order = np.argsort(-np.asarray(s, dtype=float), kind="stable")
    y = np.asarray(y)[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fp / max(1, (y == 0).sum())], np.r_[0, tp / max(1, (y == 1).sum())]


def confusion(y, s, thr):
    pred = (np.asarray(s) > thr).astype(int)
    y = np.asarray(y)
    return (int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum()),
            int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum()))  # tp tn fp fn


def metrics_at(y, s, thr):
    tp, tn, fp, fn = confusion(y, s, thr)
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"sensitivity": 100 * sens, "specificity": 100 * spec, "ppv": 100 * ppv,
            "auroc": 100 * auroc(y, s), "f1": 100 * f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "threshold": float(thr)}


def best_threshold(y, s):
    """Threshold with the best F1 (patient is at risk when score > threshold)."""
    s = np.asarray(s, dtype=float)
    cands = np.unique(s)
    cands = np.r_[cands[0] - 1e-6, (cands[:-1] + cands[1:]) / 2] if len(cands) > 1 else cands
    f1s = [metrics_at(y, s, t)["f1"] for t in cands]
    return float(cands[int(np.argmax(f1s))])


def to_patient(df, prob_col="prob"):
    g = df.groupby("patient")
    return pd.DataFrame({"label": g["label"].first(), "score": g[prob_col].mean()})


def bootstrap(y, s, thr, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    out = {k: [] for k in ("sensitivity", "specificity", "auroc")}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0 or y[i].sum() == len(i):
            continue
        m = metrics_at(y[i], s[i], thr)
        for k in out:
            out[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items() if v}


# --------------------------------------------------------------------------- data summary
def summarize(tables, root):
    summary = {"preprocessing": [
        "Open the image and convert to grey scale (ultrasound is grey anyway)",
        "Contrast boost with CLAHE (OpenCV, clip limit 2, 8 x 8 tiles)",
        "Resize to 224 x 224 (OpenCV, area interpolation)",
        "Copy the grey channel to 3 channels and scale with the ImageNet mean and std",
        "Training only: the image features of the mirrored picture are also used (augmentation)",
        "Clinical values: age / 45, weeks / 38, three vessels as 0 or 1, growth percentile / 99 "
        "(growth percentile limited to 0..100, one training value was 345)",
    ], "splits": {}}
    for name, t in tables.items():
        patients = t.groupby("patient").first()
        sizes = [Image.open(p).size for p in t["path"].sample(min(200, len(t)), random_state=0)]
        entry = {
            "patients": int(len(patients)), "images": int(len(t)),
            "patients_chd": int(patients["label"].sum()),
            "patients_no_chd": int((patients["label"] == 0).sum()),
            "images_chd": int(t["label"].sum()),
            "images_no_chd": int((t["label"] == 0).sum()),
            "images_per_view": {k: int(v) for k, v in t["view"].fillna("unknown").value_counts().items()},
            "image_width_range": [int(min(s[0] for s in sizes)), int(max(s[0] for s in sizes))],
            "image_height_range": [int(min(s[1] for s in sizes)), int(max(s[1] for s in sizes))],
            "clinical": {},
        }
        for f in om.FIELDS:
            entry["clinical"][f] = {
                "CHD_mean": float(patients.loc[patients.label == 1, f].mean()),
                "No_CHD_mean": float(patients.loc[patients.label == 0, f].mean()),
                "min": float(patients[f].min()), "max": float(patients[f].max()),
            }
        summary["splits"][name] = entry
    return summary


# --------------------------------------------------------------------------- features
def compute_features(backbone, table, tag, folder, reuse):
    path = os.path.join(folder, f"features_{tag}.npz")
    if reuse and os.path.exists(path):
        z = np.load(path)
        if len(z["orig"]) == len(table):
            print(f"  {tag}: reusing {path}")
            return z["orig"], z["flip"]
    orig, flip, t0, batch = [], [], time.time(), 32
    paths = table["path"].tolist()
    for s in range(0, len(paths), batch):
        imgs = om.to_tensor([Image.open(p) for p in paths[s:s + batch]])
        orig.append(om.extract_features(backbone, imgs))
        flip.append(om.extract_features(backbone, imgs.flip(3)))
        done = min(s + batch, len(paths))
        if (s // batch) % 10 == 0 or done == len(paths):
            print(f"  {tag}: {done}/{len(paths)} images  ({time.time() - t0:.0f} s)", flush=True)
    orig, flip = torch.cat(orig).numpy(), torch.cat(flip).numpy()
    np.savez_compressed(path, orig=orig, flip=flip)
    return orig, flip


# --------------------------------------------------------------------------- training
def train_head(tr, va, epochs, seed, lr=1e-3):
    """tr / va: dicts with orig, flip, view, clin, label, patient. Returns (head, best val AUROC)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = om.FusionHead()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    y = torch.from_numpy(np.array(tr["label"])).long()
    ratio = float((y == 0).sum()) / max(1.0, float((y == 1).sum()))
    weight = torch.tensor([1.0, min(10.0, ratio ** 0.5)])
    n, best, best_state = len(y), -1.0, None
    X = (torch.from_numpy(tr["orig"]), torch.from_numpy(tr["flip"]))
    view, clin = torch.from_numpy(tr["view"]).long(), torch.from_numpy(tr["clin"]).float()
    for epoch in range(epochs):
        head.train()
        perm = rng.permutation(n)
        for s in range(0, n, 128):
            idx = torch.from_numpy(perm[s:s + 128])
            use_flip = torch.from_numpy(rng.random(len(idx)) < 0.5)
            feat = torch.where(use_flip[:, None], X[1][idx], X[0][idx])
            c = clin[idx] + 0.02 * torch.randn(len(idx), 4)             # tiny noise on clinical values
            loss = F.cross_entropy(head(feat, view[idx], c), y[idx], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = auroc(va["patient_label"], predict_patients(head, va))
        if score >= best:
            best, best_state = score, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best


def image_probs(head, d):
    head.eval()
    with torch.no_grad():
        return F.softmax(head(torch.from_numpy(d["orig"]), torch.from_numpy(d["view"]).long(),
                              torch.from_numpy(d["clin"]).float()), 1)[:, 1].numpy()


def predict_patients(head, d):
    """patient-level scores in the order of d['patient_order']"""
    df = pd.DataFrame({"patient": d["patient"], "prob": image_probs(head, d)})
    return df.groupby("patient")["prob"].mean().reindex(d["patient_order"]).to_numpy()


def pack(table, orig, flip, idx=None):
    t = table if idx is None else table.iloc[idx]
    o = orig if idx is None else orig[idx]
    f = flip if idx is None else flip[idx]
    order = list(dict.fromkeys(t["patient"]))
    lab = t.groupby("patient")["label"].first().reindex(order).to_numpy()
    return {"orig": o, "flip": f, "view": t["view_id"].to_numpy(), "label": t["label"].to_numpy(),
            "clin": om.clinical_to_input(t[om.FIELDS].to_numpy(dtype=np.float32)),
            "patient": t["patient"].to_numpy(), "patient_order": order, "patient_label": lab}


def folds_by_patient(patient_labels, k, seed):
    """Stratified k folds over patients (numpy only)."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    for cls in (1, 0):
        codes = [p for p, l in patient_labels.items() if l == cls]
        rng.shuffle(codes)
        for i, p in enumerate(codes):
            fold_of[p] = i % k
    return fold_of


# --------------------------------------------------------------------------- plots
def make_plots(folder, test_df, fold_cols, ens_thr, oof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, teal, rose, line = "#0F2230", "#17808A", "#E4566F", "#D5DEE2"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})

    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0, 1], [0, 1], color=line, lw=1.2, ls="--")
    for c in fold_cols:
        x, y = roc_points(test_df["label"], test_df[c])
        ax.plot(x, y, color=teal, lw=0.8, alpha=0.35)
    x, y = roc_points(oof["label"], oof["score"])
    ax.plot(x, y, color="#5C6F7B", lw=1.6, ls=":",
            label=f"Cross-validation, {len(oof)} patients (AUROC {auroc(oof['label'], oof['score']):.2f})")
    x, y = roc_points(test_df["label"], test_df["ensemble"])
    ax.plot(x, y, color=rose, lw=2.4,
            label=f"Held-out test, {len(test_df)} patients (AUROC {auroc(test_df['label'], test_df['ensemble']):.2f})")
    sens = metrics_at(test_df["label"], test_df["ensemble"], ens_thr)
    ax.scatter([1 - sens["specificity"] / 100], [sens["sensitivity"] / 100], color=rose, zorder=5, s=36)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("ROC curve: our ResNet18 + clinical model", fontsize=11, color=ink)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "roc_curve.png"), dpi=160)
    plt.close(fig)

    tp, tn, fp, fn = confusion(test_df["label"], test_df["ensemble"], ens_thr)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    grid = np.array([[tn, fp], [fn, tp]])
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(1, grid.max()) * 1.4)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(grid[i, j]), ha="center", va="center", fontsize=20,
                    color="white" if grid[i, j] > grid.max() * 0.6 else ink)
    ax.set_xticks([0, 1], ["Predicted\nNormal", "Predicted\nAt risk"])
    ax.set_yticks([0, 1], ["Actual\nNo CHD", "Actual\nCHD"])
    ax.set_title(f"Held-out test set (threshold {ens_thr:.2f})", fontsize=10.5, color=ink)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "confusion_matrix.png"), dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet download (testing only)")
    ap.add_argument("--reuse-features", action="store_true", help="reuse cached image features")
    a = ap.parse_args()
    folder = om.results_dir(a.root)
    os.makedirs(folder, exist_ok=True)
    torch.manual_seed(a.seed)

    print("Step 1/5  reading the data")
    cv_tab, te_tab = om.load_split(a.root, "cross_val"), om.load_split(a.root, "test")
    summary = summarize({"cross_val": cv_tab, "test": te_tab}, a.root)
    with open(os.path.join(folder, "data_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    for k, v in summary["splits"].items():
        print(f"  {k}: {v['patients']} patients ({v['patients_chd']} CHD), {v['images']} images")

    print("Step 2/5  ResNet18 image features (frozen, ImageNet weights)")
    backbone = om.make_backbone(pretrained=not a.no_pretrained).eval()
    torch.save(backbone.state_dict(), os.path.join(folder, "backbone.pt"))
    cv_o, cv_f = compute_features(backbone, cv_tab, "cross_val", folder, a.reuse_features)
    te_o, te_f = compute_features(backbone, te_tab, "test", folder, a.reuse_features)

    print(f"Step 3/5  {a.folds}-fold cross-validation (split by patient)")
    labels = cv_tab.groupby("patient")["label"].first().to_dict()
    fold_of = folds_by_patient(labels, a.folds, a.seed)
    cv_fold = cv_tab["patient"].map(fold_of).to_numpy()
    cv_tab = cv_tab.copy()
    cv_tab["prob"] = np.nan
    states, fold_thr, val_auc = [], [], []
    test_pack = pack(te_tab, te_o, te_f)
    heads = []
    for k in range(a.folds):
        tr_idx, va_idx = np.where(cv_fold != k)[0], np.where(cv_fold == k)[0]
        tr, va = pack(cv_tab, cv_o, cv_f, tr_idx), pack(cv_tab, cv_o, cv_f, va_idx)
        head, best = train_head(tr, va, a.epochs, a.seed + k)
        va_scores = predict_patients(head, va)
        thr = best_threshold(va["patient_label"], va_scores)
        cv_tab.loc[cv_tab.index[va_idx], "prob"] = image_probs(head, va)
        heads.append(head)
        states.append({kk: v.clone() for kk, v in head.state_dict().items()})
        fold_thr.append(thr)
        val_auc.append(100 * best)
        print(f"  fold {k + 1}: validation AUROC {100 * best:.1f}, threshold {thr:.3f}", flush=True)

    oof = to_patient(cv_tab)
    ens_thr = best_threshold(oof["label"], oof["score"])

    print("Step 4/5  final evaluation on the held-out test set")
    test_df = pd.DataFrame({"label": test_pack["patient_label"]}, index=test_pack["patient_order"])
    fold_cols, per_fold = [], []
    for k, h in enumerate(heads):
        col = f"fold_{k + 1}"
        test_df[col] = predict_patients(h, test_pack)
        fold_cols.append(col)
        per_fold.append(metrics_at(test_df["label"], test_df[col], fold_thr[k]))
    test_df["ensemble"] = test_df[fold_cols].mean(axis=1)
    ens = metrics_at(test_df["label"], test_df["ensemble"], ens_thr)
    ens["ci95"] = bootstrap(test_df["label"].to_numpy(), test_df["ensemble"].to_numpy(), ens_thr)
    cv_m = metrics_at(oof["label"], oof["score"], ens_thr)

    mean = {k: float(np.mean([m[k] for m in per_fold])) for k in KEYS}
    std = {k: float(np.std([m[k] for m in per_fold])) for k in KEYS}
    metrics = {
        "model": "ResNet18 (ImageNet, frozen) + clinical fusion head",
        "config": {"epochs": a.epochs, "folds": a.folds, "seed": a.seed,
                   "pretrained_backbone": not a.no_pretrained},
        "test": {"patients": int(len(test_df)), "chd": int(test_df["label"].sum()),
                 "ensemble": ens, "folds_mean": mean, "folds_std": std, "folds": per_fold},
        "cross_validation": {"patients": int(len(oof)), "chd": int(oof["label"].sum()),
                             "at_ensemble_threshold": cv_m,
                             "val_auroc_per_fold": val_auc, "fold_thresholds": fold_thr},
        "threshold": ens_thr,
    }
    with open(os.path.join(folder, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    torch.save({"states": states, "threshold": ens_thr, "fold_thresholds": fold_thr,
                "config": metrics["config"]}, os.path.join(folder, "heads.pt"))
    test_df.rename_axis("patient").to_csv(os.path.join(folder, "test_predictions.csv"))
    oof.rename_axis("patient").to_csv(os.path.join(folder, "cv_predictions.csv"))

    print("Step 5/5  plots")
    make_plots(folder, test_df, fold_cols, ens_thr, oof)

    print("\n=== OUR MODEL, held-out 2T test set (percent) ===")
    print(f"patients {len(test_df)}, CHD {int(test_df['label'].sum())}, threshold {ens_thr:.3f}")
    print("ensemble of 5 heads:", {k: round(ens[k], 1) for k in KEYS})
    print("per fold mean +/- std:", {k: f"{mean[k]:.1f}+/-{std[k]:.1f}" for k in KEYS})
    print(f"cross-validation ({len(oof)} patients, {int(oof['label'].sum())} CHD): "
          f"AUROC {cv_m['auroc']:.1f}, sensitivity {cv_m['sensitivity']:.1f}, specificity {cv_m['specificity']:.1f}")
    print("\nSaved in", folder)


if __name__ == "__main__":
    main()
