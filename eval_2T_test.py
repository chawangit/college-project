"""Run the authors' Heart-ViT checkpoints on the second-trimester TEST set (4 folds).

Windows-friendly replacement for  scripts/test/2T/heart-vit.sh  (same settings).
Run from the Heartbeat folder:

    python eval_2T_test.py            # runs the 4 folds, then prints a summary
    python eval_2T_test.py --dry-run  # only prints the commands

Output: logs/eval/2T/heart-vit/test/fold_<n>/predictions.json and test.log
"""
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# fold: (view_embedding_dim, adanorm_layers, heads, threshold)
# copied from scripts/test/2T/heart-vit.sh
FOLDS = {
    1: (8, 2, 2, 0.44),
    2: (16, 3, 3, 0.03),
    3: (16, 3, 3, 0.47),
    4: (16, 2, 2, 0.33),
}
KEYS = ["sensitivity", "specificity", "ppv", "auroc", "f1"]
dry_run = "--dry-run" in sys.argv

scores = {k: [] for k in KEYS}
for fold, (dim, layers, heads, threshold) in FOLDS.items():
    out_dir = os.path.join(HERE, "logs", "eval", "2T", "heart-vit", "test", f"fold_{fold}")
    ckpt = os.path.join(HERE, "checkpoints", "2T", "heart-vit", f"heart-vit_fold_{fold}.pth")
    cmd = [
        sys.executable, os.path.join(HERE, "run_eval.py"),
        "--arch", "heart-vit", "--cohort", "2T", "--split", "test", "--fold", str(fold),
        "--dim", str(dim), "--adanorm-layers", str(layers),
        "--adanorm-attention-heads", str(heads),
        "--ckpt", ckpt, "--threshold", str(threshold),
        "--out", os.path.join(out_dir, "predictions.json"),
    ]
    print(f"\n=== fold {fold} ===")
    print(" ".join(cmd))
    if dry_run:
        continue
    if not os.path.exists(ckpt):
        sys.exit(f"Checkpoint not found: {ckpt}")
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run(cmd, check=True, cwd=HERE)

    with open(os.path.join(out_dir, "test.log")) as fh:
        last = [line for line in fh.read().splitlines() if line.strip()][-1]
    found = dict(re.findall(r"([a-z0-9]+) (-?\d+\.\d+)", last))
    for k in KEYS:
        scores[k].append(100 * float(found[k]))
    print("fold", fold, {k: round(scores[k][-1], 2) for k in KEYS})

if not dry_run:
    print("\n=== Heart-ViT, 2T test set, mean +/- std over the 4 folds (percent) ===")
    for k in KEYS:
        print(f"{k:12s} {statistics.mean(scores[k]):6.2f} +/- {statistics.stdev(scores[k]):5.2f}")
    print("\nPublished (README): sensitivity 79.17 +/- 8.33, specificity 93.18 +/- 2.29, "
          "ppv 56.95 +/- 6.99, auroc 88.56 +/- 3.80, f1 65.63 +/- 2.09")
