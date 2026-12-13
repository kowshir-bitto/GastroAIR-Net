"""
D1/D4/D5/D6 (dataset) and M1/M3/M4/M5 (architecture schematics).

D3 already exists (CLAHE before/after) and is not regenerated here.
M2 is deliberately absent: it would show the Mamba/SSM block, and the backbone was
pivoted away from Vision Mamba - drawing it would put a component in the paper that
is not in the model.

Two choices that keep these figures honest rather than flattering:

D1 samples each class at the 10th, 50th and 90th percentile of FOV-restricted
Laplacian variance instead of picking good-looking frames. The dataset has a real
quality spread - Cancer's median sharpness is 293 against Polyp Normal's 554 - and a
grid of the prettiest frames would hide exactly the confound this project measured.

D4 plots the class WEIGHTS actually used, not a before/after resampling picture.
Balancing here is inverse-frequency weighting in the loss; no oversampling was
performed, and drawing a "balanced dataset" bar chart would describe a method that
was never run.

    python Codes/src/viz/data_model_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from contracts import (CLASS_NAMES, IMAGE_ROOTS, MANIFEST, NUM_CLASSES,  # noqa: E402
                       PROJECT_ROOT, REGISTRY_CSV, RUNS_DIR, SPLITS_CSV)

DFIG = PROJECT_ROOT / "Outputs" / "figures" / "data"
MFIG = PROJECT_ROOT / "Outputs" / "figures" / "model"
CB = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"]


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  ->", f"{path}.png")


# --------------------------------------------------------------------------
def d1(man):
    pct = [10, 50, 90]
    fig, axes = plt.subplots(NUM_CLASSES, len(pct),
                             figsize=(2.5 * len(pct), 2.62 * NUM_CLASSES))
    for r, c in enumerate(CLASS_NAMES):
        sub = man[man.cls == c]
        for j, q in enumerate(pct):
            v = np.percentile(sub.blur_lap_var, q)
            row = sub.iloc[(sub.blur_lap_var - v).abs().argsort().iloc[0]]
            ax = axes[r, j]; ax.set_xticks([]); ax.set_yticks([])
            with Image.open(IMAGE_ROOTS["raw"] / row.relpath) as im:
                ax.imshow(np.asarray(im.convert("RGB").resize((224, 224))))
            ax.set_title(f"p{q}  blur {row.blur_lap_var:.0f}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{c}\nn={len(sub)}", fontsize=9)
                ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("D1  Representative frames, sampled at the 10th, 50th and 90th "
                 "percentile of FOV-restricted Laplacian variance\n"
                 "(sharpness varies systematically by class - median 293 for "
                 "Cancer against 554 for Polyp Normal - so a grid of the best "
                 "frames would misrepresent the set)", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    save(fig, DFIG / "D1_class_samples")


def d4(man, df):
    counts = man.cls.value_counts().reindex(CLASS_NAMES)
    weights = None
    for d in sorted(RUNS_DIR.glob("*__swin_tiny__gastropath__f0__s42")):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        w = cfg.get("loss", {}).get("class_weights")
        if w:
            weights = list(w)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    x = np.arange(NUM_CLASSES)
    a1.bar(x, counts.values, color=CB, edgecolor="black", linewidth=0.6)
    for xi, v in zip(x, counts.values):
        a1.text(xi, v + 18, f"{v}\n{100*v/counts.sum():.1f} %", ha="center",
                fontsize=8)
    a1.set_xticks(x); a1.set_xticklabels(CLASS_NAMES, rotation=20, ha="right",
                                         fontsize=9)
    a1.set_ylabel("images"); a1.set_title("D4a  Natural class distribution "
                                          f"(n={counts.sum()}, imbalance "
                                          f"{counts.max()/counts.min():.2f}:1)",
                                          fontsize=10)
    a1.grid(axis="y", alpha=0.25)

    if weights:
        a2.bar(x, weights, color=CB, edgecolor="black", linewidth=0.6)
        for xi, w in zip(x, weights):
            a2.text(xi, w + 0.02, f"{w:.3f}", ha="center", fontsize=8.5)
        a2.axhline(1.0, ls="--", color="0.4", lw=1)
        a2.set_ylabel("loss weight (inverse frequency, mean 1)")
    else:
        a2.text(0.5, 0.5, "no class_weights found in config.yaml",
                ha="center", va="center")
    a2.set_xticks(x); a2.set_xticklabels(CLASS_NAMES, rotation=20, ha="right",
                                         fontsize=9)
    a2.set_title("D4b  How balancing is actually applied", fontsize=10)
    a2.grid(axis="y", alpha=0.25)
    fig.suptitle("D4  Class balance. Balancing is inverse-frequency weighting in "
                 "the LOSS, applied to the training fold only - no resampling, so "
                 "image counts are unchanged.", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save(fig, DFIG / "D4_class_balance")


def d5(man, n=4):
    sys.path.insert(0, str(_SRC))
    try:
        # The real pipeline, so the figure shows what actually trains the model.
        from data.transforms import build_transform
        tf = build_transform("standard", 224)
    except Exception as exc:                                       # noqa: BLE001
        print(f"  D5: could not load the real transform pipeline ({exc}); "
              "skipping rather than drawing an invented one")
        return
    fig, axes = plt.subplots(NUM_CLASSES, n + 1,
                             figsize=(2.2 * (n + 1), 2.35 * NUM_CLASSES))
    rng = np.random.default_rng(42)
    for r, c in enumerate(CLASS_NAMES):
        sub = man[man.cls == c]
        row = sub.iloc[len(sub) // 2]
        with Image.open(IMAGE_ROOTS["raw"] / row.relpath) as im:
            arr = np.asarray(im.convert("RGB").resize((224, 224)))
        axes[r, 0].imshow(arr); axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])
        axes[r, 0].set_ylabel(c, fontsize=9)
        if r == 0:
            axes[r, 0].set_title("source", fontsize=9)
        for j in range(1, n + 1):
            ax = axes[r, j]; ax.axis("off")
            try:
                out = tf(image=arr)["image"]
                out = np.asarray(out)
                if out.ndim == 3 and out.shape[0] == 3:
                    out = out.transpose(1, 2, 0)
                out = (out - out.min()) / (np.ptp(out) or 1)
                ax.imshow(out)
            except Exception:                                      # noqa: BLE001
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=8)
            if r == 0:
                ax.set_title(f"draw {j}", fontsize=9)
    fig.suptitle("D5  Augmentation draws from the 'standard' pipeline, applied to "
                 "the TRAIN fold only.\nConservative by design: these frames are "
                 "letterboxed, so heavy affine or large crops would drag black "
                 "padding into the field of view.", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    save(fig, DFIG / "D5_augmentation")


def d6():
    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
    steps = [
        ("Raw GastroPath\n4,598 images, 512x512, 5 classes", "#cfe3f5"),
        ("Quality descriptors + perceptual hashes\nblur, brightness, contrast, "
         "saturation, specular, FOV fill\n(measured inside the FOV, not the "
         "whole canvas)", "#cfe3f5"),
        ("DINOv2 embeddings -> complete-linkage clusters\n3,576 pseudo-groups at "
         "cosine d=0.15; 39.8 % of images\nsit in multi-image groups", "#d6f0dd"),
        ("Frozen group-aware stratified 5-fold split\n60/20/20 per fold; a cluster "
         "never crosses a boundary\nData/splits/folds.csv - written once", "#d6f0dd"),
        ("Train fold only: inverse-frequency loss weights\n+ conservative "
         "augmentation\n(val and test keep the natural distribution)", "#fde4cf"),
    ]
    y = 11.0
    for txt, col in steps:
        ax.add_patch(mpatches.FancyBboxPatch((0.4, y - 1.15), 5.6, 1.35,
                                             boxstyle="round,pad=0.08",
                                             fc=col, ec="black", lw=1.0))
        ax.text(3.2, y - 0.47, txt, ha="center", va="center", fontsize=8.6)
        if y > 3.2:
            ax.annotate("", xy=(3.2, y - 1.35), xytext=(3.2, y - 1.15),
                        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="black"))
        y -= 2.1

    rejected = [
        ("Blur filtering - NOT applied", "a threshold of 200 would drop 19.3 % of\n"
         "Cancer but 0.3 % of Polyp Normal"),
        ("pHash single-linkage grouping - REJECTED", "chains: largest cluster "
         "4 -> 43 -> 803 -> 2,371\nas the threshold moves 6 -> 12"),
        ("Gray-world white balance - REJECTED", "pushes mucosa to a cyan cast and\n"
         "destroys erythema, the GERD signal"),
        ("CLAHE - available, not in the main path", "raises the acquisition-probe "
         "floor\n0.514 -> 0.545, so it is an ablation row"),
    ]
    ax.text(8.2, 11.3, "Decisions taken and why", fontsize=9.5, weight="bold",
            ha="center")
    yy = 10.4
    for head, body in rejected:
        ax.add_patch(mpatches.FancyBboxPatch((6.3, yy - 1.35), 3.5, 1.5,
                                             boxstyle="round,pad=0.06",
                                             fc="#f7f7f7", ec="#999999", lw=0.9,
                                             ls="--"))
        ax.text(8.05, yy - 0.28, head, ha="center", fontsize=7.8, weight="bold")
        ax.text(8.05, yy - 0.86, body, ha="center", fontsize=7.1, color="0.25")
        yy -= 1.85
    ax.set_title("D6  Preprocessing pipeline as actually run, with the paths not "
                 "taken\n(a flowchart showing only the happy path hides the "
                 "methodological choices)", fontsize=10.5)
    save(fig, DFIG / "D6_pipeline")


# --------------------------------------------------------------------------
def _box(ax, xy, w, h, text, fc, fontsize=8.0, ls="-"):
    ax.add_patch(mpatches.FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.05",
                                         fc=fc, ec="black", lw=1.0, ls=ls))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize)


def m1(df):
    g = df[(df.dataset == "gastropath")].groupby("variant").params_m.mean()
    p_base = g.get("swin_tiny", float("nan"))
    p_full = g.get("dap_air", float("nan"))
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    _box(ax, (0.2, 2.5), 1.5, 1.1, "input\n224x224x3", "#eeeeee")
    _box(ax, (2.1, 2.5), 2.3, 1.1,
         "Swin-T trunk\n4 stages\n-> 7x7x768", "#cfe3f5")
    _box(ax, (4.9, 2.5), 1.5, 1.1, "mean pool\n768", "#cfe3f5")
    _box(ax, (6.9, 2.5), 1.6, 1.1, "linear head\n768 -> 5", "#cfe3f5")
    _box(ax, (9.0, 2.5), 1.5, 1.1, "logits\n5", "#eeeeee")
    for x0, x1 in ((1.7, 2.1), (4.4, 4.9), (6.4, 6.9), (8.5, 9.0)):
        ax.annotate("", xy=(x1, 3.05), xytext=(x0, 3.05),
                    arrowprops=dict(arrowstyle="-|>", lw=1.5))

    _box(ax, (2.1, 4.5), 2.3, 0.85,
         "DAP\nHyperKvasir-adapted weights\n(initialisation only)", "#d6f0dd",
         fontsize=7.4)
    ax.annotate("", xy=(3.25, 3.6), xytext=(3.25, 4.5),
                arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#2a7a4b"))
    _box(ax, (4.6, 0.5), 3.1, 1.3,
         "AIR  auxiliary head\ngradient reversal (lambda ramped 0->0.3)\n"
         "predicts 6 acquisition descriptors\nDELETED AFTER TRAINING",
         "#fde4cf", fontsize=7.2, ls="--")
    ax.annotate("", xy=(6.15, 1.8), xytext=(5.65, 2.5),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#b3651b",
                                linestyle="--"))
    _box(ax, (8.6, 0.5), 3.0, 1.3,
         "CDC  loss only\ncost matrix from the MEASURED\nconfusion + margin on "
         "confusable pairs", "#f5d6e6", fontsize=7.2, ls="--")
    ax.annotate("", xy=(10.1, 1.8), xytext=(9.75, 2.5),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#9c3f6d",
                                linestyle="--"))
    ax.text(6.0, 5.65,
            f"M1  GastroAIR-Net.  Inference parameters {p_full:.2f} M vs "
            f"{p_base:.2f} M for the plain base - the three components add "
            f"NOTHING to the inference graph.",
            ha="center", fontsize=9.6)
    ax.text(6.0, 0.12,
            "Design rule, forced by measurement: no new randomly-initialised "
            "block in the forward path. A 2.4M-parameter attention block cost "
            "0.0221 macro-F1 on this dataset.",
            ha="center", fontsize=8, color="0.3")
    save(fig, MFIG / "M1_gastroair")


def m3_m4():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for ax in (a1, a2):
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")

    _box(a1, (0.3, 2.4), 1.7, 1.2, "patch tokens\n(B, 49, 768)", "#eeeeee")
    _box(a1, (2.4, 4.0), 1.9, 1.0, "5 learnable\nclass queries", "#f5d6e6")
    _box(a1, (2.4, 2.4), 1.9, 1.2, "multi-head\ncross-attention", "#f5d6e6")
    _box(a1, (4.7, 2.4), 1.9, 1.2, "5 class\ndescriptors\n(B, 5, 768)", "#f5d6e6")
    _box(a1, (7.0, 2.4), 1.7, 1.2, "per-class\nscalar -> logits", "#f5d6e6")
    for x0, x1 in ((2.0, 2.4), (4.3, 4.7), (6.6, 7.0)):
        a1.annotate("", xy=(x1, 3.0), xytext=(x0, 3.0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4))
    a1.annotate("", xy=(3.35, 3.6), xytext=(3.35, 4.0),
                arrowprops=dict(arrowstyle="-|>", lw=1.3))
    a1.set_title("M3  Class-aware cross-attention  —  REJECTED VARIANT",
                 fontsize=10.5, color="#B00000")
    a1.text(5.0, 1.3,
            "Measured: -0.0221 macro-F1 (paired t p=0.029, d=-1.49), negative on\n"
            "5 of 5 folds, in two separate designs. +2.4M parameters on 2,758\n"
            "training images. Shown as what was tried, not as a contribution.",
            ha="center", fontsize=8, color="0.25")

    _box(a2, (0.3, 2.4), 1.7, 1.2, "pooled\nfeature 768", "#eeeeee")
    _box(a2, (2.4, 2.4), 1.9, 1.2, "evidence head\nsoftplus -> e >= 0", "#e6dcf5")
    _box(a2, (4.7, 2.4), 1.9, 1.2, "alpha = e + 1\nDirichlet", "#e6dcf5")
    _box(a2, (7.0, 3.3), 2.3, 0.9, "p = alpha / S", "#e6dcf5")
    _box(a2, (7.0, 1.9), 2.3, 0.9, "u = K / S\n(vacuity)", "#e6dcf5")
    for x0, x1 in ((2.0, 2.4), (4.3, 4.7)):
        a2.annotate("", xy=(x1, 3.0), xytext=(x0, 3.0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4))
    for y in (3.75, 2.35):
        a2.annotate("", xy=(7.0, y), xytext=(6.6, 3.0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3))
    a2.set_title("M4  Evidential head and uncertainty  —  REJECTED VARIANT",
                 fontsize=10.5, color="#B00000")
    a2.text(5.0, 1.0,
            "Measured: -0.0209 macro-F1 (p=0.0009, d=-3.95). Temperature scaling,\n"
            "one parameter at zero accuracy cost, beat it on every metric\n"
            "(ECE 0.028 vs 0.043). An earlier evidence-collapse bug was fixed\n"
            "first, so this refutes a working implementation.",
            ha="center", fontsize=8, color="0.25")
    fig.tight_layout()
    save(fig, MFIG / "M3_M4_rejected_variants")


def m5(df):
    m = df[df.dataset == "gastropath"]
    keep = m.variant.value_counts()
    m = m[m.variant.isin(keep[keep >= 5].index)]
    base = ["resnet50", "efficientnet_b0", "vit_small", "swin_tiny", "deit_small"]
    g = m[m.variant.isin(base)].groupby("variant").agg(
        params=("params_m", "mean"), gflops=("gflops", "mean"),
        f1=("macro_f1", "mean"), f1sd=("macro_f1", "std")).reindex(base)
    fam = {"resnet50": "CNN (residual)", "efficientnet_b0": "CNN (compound-scaled)",
           "vit_small": "ViT (global attention)",
           "swin_tiny": "Swin (windowed, hierarchical)",
           "deit_small": "DeiT (distilled ViT)"}
    fig, ax = plt.subplots(figsize=(10.6, 3.6))
    ax.axis("off")
    cols = ["model", "family", "params (M)", "GFLOPs", "macro-F1 (5 folds)"]
    cells = [[v, fam[v], f"{r.params:.2f}", f"{r.gflops:.2f}",
              f"{r.f1:.4f} ± {r.f1sd:.4f}"] for v, r in g.iterrows()]
    t = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="left")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
    for j in range(len(cols)):
        t[0, j].set_facecolor("#dde6f0"); t[0, j].set_text_props(weight="bold")
    ax.set_title("M5  Baseline architectures. Parameters and GFLOPs are measured "
                 "from the built models, not quoted from the papers.", fontsize=10)
    save(fig, MFIG / "M5_baselines")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    man = pd.read_csv(MANIFEST)
    df = pd.read_csv(REGISTRY_CSV)
    want = set(args.only or ["d1", "d4", "d5", "d6", "m1", "m3m4", "m5"])
    if "d1" in want: print("D1"); d1(man)
    if "d4" in want: print("D4"); d4(man, df)
    if "d5" in want: print("D5"); d5(man)
    if "d6" in want: print("D6"); d6()
    if "m1" in want: print("M1"); m1(df)
    if "m3m4" in want: print("M3/M4"); m3_m4()
    if "m5" in want: print("M5"); m5(df)
    print("\nM2 not drawn: it would depict the Mamba/SSM block, and the backbone "
          "was pivoted away from Vision Mamba.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
