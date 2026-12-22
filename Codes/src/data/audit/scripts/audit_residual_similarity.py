"""
Residual cross-partition image similarity of the GastroPath split (editor item 8).

Given DINOv2 embeddings (embed_images.py), it
  1. rebuilds the near-duplicate pseudo-groups exactly as build_pseudo_groups.py
     does (complete linkage, cosine distance, within class, d* = 0.15);
  2. takes the folds from --folds (the frozen Data/splits/folds.csv) or, if none
     is given, rebuilds them with StratifiedGroupKFold(5, shuffle=True, seed 42);
  3. for every test image of every fold, finds its nearest TRAINING image by
     cosine distance, and reports the share of test images whose nearest
     training image is closer than 0.05 / 0.10 / 0.15;
  4. repeats step 3 for a plain random (group-unaware) stratified split with the
     same seed, so the effect of the grouping is measured, not assumed.

    python audit_residual_similarity.py --emb Data/audit/gastropath --out Outputs/audit
    python audit_residual_similarity.py --emb ... --folds Data/splits/folds.csv
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

THRESH = (0.05, 0.10, 0.15)


def pseudo_groups(emb, classes, d_star=0.15):
    groups = np.full(len(emb), -1, dtype=np.int64)
    nxt = 0
    for cls in sorted(set(classes.tolist())):
        idx = np.flatnonzero(classes == cls)
        d = np.clip(1.0 - emb[idx] @ emb[idx].T, 0.0, 2.0)
        np.fill_diagonal(d, 0.0)
        lab = AgglomerativeClustering(n_clusters=None, distance_threshold=d_star,
                                      metric="precomputed", linkage="complete").fit_predict(d)
        groups[idx] = lab + nxt
        nxt += lab.max() + 1
    return groups


def nn_dist(emb, test_idx, train_idx):
    sim = emb[test_idx] @ emb[train_idx].T
    return 1.0 - sim.max(axis=1)


def report(emb, fold_of, classes=None, relpaths=None, flag_out=None, flag_t=0.10):
    rows, all_d, flags = [], [], []
    for k in sorted(set(fold_of.tolist())):
        te = np.flatnonzero(fold_of == k)
        tr = np.flatnonzero(fold_of != k)
        sim = emb[te] @ emb[tr].T
        j = sim.argmax(axis=1)
        d = 1.0 - sim[np.arange(len(te)), j]
        if flag_out is not None:
            for a, b, dd in zip(te, tr[j], d):
                if dd <= flag_t:
                    flags.append({"fold": int(k), "test_relpath": relpaths[a], "test_cls": classes[a],
                                  "train_relpath": relpaths[b], "train_cls": classes[b],
                                  "cos_dist": float(dd), "same_class": bool(classes[a] == classes[b])})
        all_d.append(d)
        rows.append({"fold": int(k), "n_test": int(len(te)),
                     "median_nn_dist": float(np.median(d)),
                     **{f"pct_nn_le_{t}": float(100 * np.mean(d <= t)) for t in THRESH}})
    if flag_out is not None:
        pd.DataFrame(flags).to_csv(flag_out, index=False)
    d = np.concatenate(all_d)
    pooled = {"median_nn_dist": float(np.median(d)),
              **{f"pct_nn_le_{t}": float(100 * np.mean(d <= t)) for t in THRESH},
              **{f"n_nn_le_{t}": int(np.sum(d <= t)) for t in THRESH}}
    return rows, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, type=Path, help="prefix of .npy/.csv from embed_images.py")
    ap.add_argument("--folds", type=Path, help="frozen folds.csv with columns relpath, fold")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    emb = np.load(args.emb.with_suffix(".npy"))
    meta = pd.read_csv(args.emb.with_suffix(".csv"))
    classes = meta["cls"].to_numpy()
    groups = pseudo_groups(emb, classes)
    c = Counter(groups.tolist())
    gstats = {"n_groups": len(c), "n_multi": sum(1 for v in c.values() if v > 1),
              "images_in_multi": sum(v for v in c.values() if v > 1), "largest": max(c.values())}

    if args.folds:
        f = pd.read_csv(args.folds)
        fold_of = meta["relpath"].map(dict(zip(f["relpath"], f["fold"]))).to_numpy()
        source = f"frozen folds ({args.folds.name})"
        if "pseudo_group" in f.columns:
            groups = meta["relpath"].map(dict(zip(f["relpath"], f["pseudo_group"]))).to_numpy()
            c = Counter(groups.tolist())
            gstats = {"n_groups": len(c), "n_multi": sum(1 for v in c.values() if v > 1),
                      "images_in_multi": sum(v for v in c.values() if v > 1), "largest": max(c.values())}
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
        fold_of = np.zeros(len(emb), dtype=int)
        for k, (_, te) in enumerate(sgkf.split(emb, classes, groups)):
            fold_of[te] = k
        source = f"rebuilt StratifiedGroupKFold(5, shuffle, seed {args.seed})"

    leak = sum(1 for g in set(groups.tolist()) if len(set(fold_of[groups == g].tolist())) > 1)

    rnd = np.zeros(len(emb), dtype=int)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=args.seed).split(emb, classes)):
        rnd[te] = k

    args.out.mkdir(parents=True, exist_ok=True)
    g_rows, g_pool = report(emb, fold_of, classes, meta["relpath"].to_numpy(),
                            flag_out=args.out / "flagged_test_images.csv")
    r_rows, r_pool = report(emb, rnd)
    out = {"pseudo_groups": gstats, "split_source": source, "groups_split_across_folds": leak,
           "group_aware": {"per_fold": g_rows, "pooled": g_pool},
           "random_split": {"per_fold": r_rows, "pooled": r_pool}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "residual_similarity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
