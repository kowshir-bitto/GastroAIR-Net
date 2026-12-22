"""
Sensitivity analysis for editor item 8: re-score every finished run with the
test images flagged by audit_residual_similarity.py removed, and compare the
models again with the same paired tests as the paper.

    # GastroPath, item 8 (flags from audit_residual_similarity.py)
    python Codes/scripts/rescore_excluding.py --runs Outputs/runs \
        --flags Outputs/audit/flagged_test_images.csv --same-class-only \
        --out Outputs/audit/rescored_gastropath.csv
    # GastroVision, item 7 (images that also occur in HyperKvasir)
    python Codes/scripts/rescore_excluding.py --runs Outputs/runs --dataset gastrovision \
        --flags Outputs/audit/gastrovision_in_hyperkvasir.csv \
        --out Outputs/audit/rescored_gastrovision.csv

Each run directory holds probs.npy, labels.npy and sample_ids.csv (see README,
"The run-artifact contract"); sample_ids.csv must contain the image relpath.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--flags", type=Path, required=True)
    ap.add_argument("--same-class-only", action="store_true",
                    help="exclude only test images whose close training neighbour has the SAME label")
    ap.add_argument("--dataset", default="gastropath")
    ap.add_argument("--reference", default="swin_tiny__baseline")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fl = pd.read_csv(args.flags)
    if args.same_class_only and "same_class" in fl.columns:
        fl = fl[fl["same_class"]]
    col0 = "test_relpath" if "test_relpath" in fl.columns else "relpath"
    drop = set(fl[col0].astype(str).str.replace("\\\\", "/", regex=False))

    rows = []
    for run in sorted(args.runs.iterdir()):
        if args.dataset not in run.name or not (run / "probs.npy").exists():
            continue
        model_variant = "__".join(run.name.split("__")[:2])
        fold = run.name.split("__f")[-1].split("__")[0]
        probs = np.load(run / "probs.npy")
        labels = np.load(run / "labels.npy")
        ids = pd.read_csv(run / "sample_ids.csv")
        col = next(c for c in ids.columns if "path" in c.lower())
        rel = ids[col].astype(str).str.replace("\\\\", "/", regex=False)
        keep = ~rel.apply(lambda p: any(p.endswith(d) or d.endswith(p) for d in drop)).to_numpy()
        pred = probs.argmax(1)
        rows.append({"model": model_variant, "fold": int(fold), "n_test": len(labels),
                     "n_kept": int(keep.sum()),
                     "macro_f1_all": f1_score(labels, pred, average="macro"),
                     "macro_f1_excl": f1_score(labels[keep], pred[keep], average="macro")})
    df = pd.DataFrame(rows).sort_values(["model", "fold"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summ = df.groupby("model")[["macro_f1_all", "macro_f1_excl"]].agg(["mean", "std"])
    print(summ.round(4))
    if args.reference in set(df.model):
        ref = df[df.model == args.reference].set_index("fold")["macro_f1_excl"]
        for m in sorted(set(df.model) - {args.reference}):
            x = df[df.model == m].set_index("fold")["macro_f1_excl"].reindex(ref.index)
            if x.notna().all():
                print(f"{m:40s} delta={x.mean() - ref.mean():+.4f}  paired t p={ttest_rel(x, ref).pvalue:.3f}")


if __name__ == "__main__":
    main()
