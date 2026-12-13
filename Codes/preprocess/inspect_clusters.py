"""
Stage S1b-check - look at what the clustering actually merged.

A grouping threshold picked from cluster-size statistics alone is a guess.  These
two contact sheets make it inspectable:

  clusters_d<t>.png   largest within-class clusters at threshold t.  Rows should
                      look like the same lesion from slightly different angles.
                      If a row shows plainly different anatomy, t is too loose.

  cross_class.png     highest-similarity pairs carrying *different* labels.
                      Genuine label conflicts must be adjudicated; merely similar
                      normal mucosa is expected and harmless.

    python inspect_clusters.py --root "GastroPath Dataset" \
        --manifest Data/interim/manifest.csv --emb Data/interim/dinov2_embeddings.npy \
        --out Outputs/figures/data --thresholds 0.08 0.10 0.15
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import AgglomerativeClustering

THUMB = 160


def cluster_within_class(emb, classes, threshold):
    groups = np.full(len(emb), -1, dtype=np.int64)
    nxt = 0
    for cls in sorted(set(classes.tolist())):
        idx = np.flatnonzero(classes == cls)
        if len(idx) == 1:
            groups[idx[0]] = nxt
            nxt += 1
            continue
        d = np.clip(1.0 - emb[idx] @ emb[idx].T, 0.0, 2.0)
        np.fill_diagonal(d, 0.0)
        lab = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                      metric="precomputed",
                                      linkage="complete").fit_predict(d)
        groups[idx] = lab + nxt
        nxt += lab.max() + 1
    return groups


def thumb(root: Path, relpath: str) -> np.ndarray:
    with Image.open(root / relpath) as im:
        return np.asarray(im.convert("RGB").resize((THUMB, THUMB),
                                                   Image.Resampling.BILINEAR))


def sheet_clusters(root, df, emb, threshold, out: Path, n_rows=10):
    """One row per cluster, widest clusters first, spread across classes."""
    g = cluster_within_class(emb, df["cls"].to_numpy(), threshold)
    sizes = Counter(g.tolist())
    multi = sorted((gid for gid, n in sizes.items() if n > 1),
                   key=lambda gid: -sizes[gid])
    if not multi:
        print(f"  d={threshold}: no multi-image clusters, nothing to draw")
        return

    # Round-robin over classes so one class cannot fill the whole sheet.
    by_cls = {}
    for gid in multi:
        c = df["cls"].to_numpy()[g == gid][0]
        by_cls.setdefault(c, []).append(gid)
    picked, i = [], 0
    while len(picked) < min(n_rows, len(multi)):
        added = False
        for c in sorted(by_cls):
            if i < len(by_cls[c]):
                picked.append(by_cls[c][i])
                added = True
                if len(picked) == min(n_rows, len(multi)):
                    break
        if not added:
            break
        i += 1

    max_w = max(sizes[gid] for gid in picked)
    fig, axes = plt.subplots(len(picked), max_w,
                             figsize=(1.5 * max_w, 1.62 * len(picked)))
    axes = np.atleast_2d(axes)
    for r, gid in enumerate(picked):
        members = np.flatnonzero(g == gid)
        # Order by distance from the cluster centroid: most typical frame first.
        c = emb[members].mean(0)
        members = members[np.argsort(-(emb[members] @ c))]
        cls = df["cls"].to_numpy()[members[0]]
        for k in range(max_w):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(members):
                rel = df["relpath"].to_numpy()[members[k]]
                ax.imshow(thumb(root, rel))
                sim = float(emb[members[k]] @ emb[members[0]])
                ax.set_title(Path(rel).name if k == 0 else f"cos {sim:.3f}",
                             fontsize=6.5)
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(f"{cls}\nn={len(members)}", fontsize=7)

    fig.suptitle(f"Within-class clusters, complete linkage, cosine d <= {threshold}"
                 f"   ({len(multi)} multi-image clusters, "
                 f"{100*sum(sizes[x] for x in multi)/len(df):.1f} % of images)",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p = out / f"clusters_d{threshold:.2f}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {p}")


def sheet_cross_class(root, pairs: pd.DataFrame, out: Path, n=8):
    pairs = pairs.head(n)
    if pairs.empty:
        print("  no cross-class pairs to draw")
        return
    fig, axes = plt.subplots(2, len(pairs), figsize=(1.55 * len(pairs), 3.6))
    axes = np.atleast_2d(axes)
    for k, (_, r) in enumerate(pairs.iterrows()):
        for row, (rel, cls) in enumerate([(r["a"], r["cls_a"]), (r["b"], r["cls_b"])]):
            ax = axes[row, k]
            ax.imshow(thumb(root, rel))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{cls}\n{Path(rel).name}", fontsize=6.5)
        axes[0, k].set_xlabel(f"cos {r['cosine_sim']:.3f}", fontsize=7)
    fig.suptitle("Highest-similarity pairs carrying different labels", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = out / "cross_class_pairs.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {p}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--emb", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.08, 0.10, 0.15])
    ap.add_argument("--cross-class-csv", type=Path,
                    default=Path("Data/interim/cross_class_pairs.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    emb = np.load(args.emb)
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.root.resolve()

    for t in args.thresholds:
        sheet_clusters(root, df, emb, t, args.out)
    if args.cross_class_csv.exists():
        sheet_cross_class(root, pd.read_csv(args.cross_class_csv), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
