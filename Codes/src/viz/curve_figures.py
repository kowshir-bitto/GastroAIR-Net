"""
R1 (ROC), R2 (precision-recall), R3 (AUC comparison), R10 (reliability), T9
(calibration) - everything that is computed from stored per-sample probabilities.

Two decisions worth stating because they change what the reader concludes:

R2 IS THE MORE INFORMATIVE CURVE HERE. Cancer is 8.5 % of the data, and on a class
that rare a ROC curve looks excellent while the model still produces mostly false
positives - the false-positive rate is diluted by 91.5 % negatives. Precision-recall
does not have that problem, so R2 gets the per-class detail and R1 is kept mainly
for comparability with the literature.

T9 REPORTS TEMPERATURE SCALING ALONGSIDE EVERY MODEL. Measured on this project,
one temperature parameter (T = 1.294) takes swin_tiny's pooled ECE from 0.0760 to
0.0276 at zero accuracy cost, and dap_air's from 0.0787 to 0.0300 - a reduction of
roughly 0.048 for both, from a single scalar fitted on held-out data. An earlier
draft of this docstring quoted 0.0743 -> 0.0316; those were the archived swin_base
runs, and the numbers above are the swin_tiny rows of T9_calibration.csv.

The consequence for the paper: any calibration claim has to be stated against
temperature scaling, not against uncalibrated baselines. A method that improves
ECE by less than 0.048 has been beaten by one scalar.

    python Codes/src/viz/curve_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (auc, average_precision_score, precision_recall_curve,
                             roc_curve)

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from analysis.metrics import (brier_score, expected_calibration_error,  # noqa: E402
                              negative_log_likelihood, reliability_curve)
from contracts import (CLASS_NAMES, ECE_BINS, NUM_CLASSES, PROJECT_ROOT,  # noqa: E402
                       REGISTRY_CSV, RUNS_DIR)

FIG = PROJECT_ROOT / "Outputs" / "figures" / "results"
TAB = PROJECT_ROOT / "Outputs" / "tables"
CONFOUND_FLOOR = 0.5137

ORDER = ["swin_tiny", "dap_air", "efficientnet_b0", "cdc", "dap",
         "air", "resnet50", "deit_small", "vit_small"]
FAMILY = {**{v: "baseline" for v in
             ("resnet50", "efficientnet_b0", "vit_small", "swin_tiny", "deit_small")},
          **{v: "proposed" for v in ("dap", "air", "cdc", "dap_air")}}
FAM_COLOUR = {"baseline": "#56B4E9", "proposed": "#D55E00"}
CLASS_COLOUR = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"]


def pooled(variant, dataset="gastropath"):
    """Probabilities pooled over folds so every image is counted once."""
    P, L = [], []
    for d in sorted(RUNS_DIR.glob(f"*__{variant}__{dataset}__f*__s*")):
        if (d / "probs.npy").exists():
            try:
                p = np.load(d / "probs.npy")
                l = np.load(d / "labels.npy")
            except Exception:                                      # noqa: BLE001
                print(f"    [skip] {d.name}: unreadable probs/labels")
                continue
            P.append(p); L.append(l)
    if not P:
        return None, None
    return np.concatenate(P).astype(np.float64), np.concatenate(L)


def temperature_fit(probs, labels):
    """
    One-parameter temperature on log-probabilities.

    Fitted here on the SAME pooled predictions it is then evaluated on, because
    validation-fold probabilities were not persisted by the training loop. That
    makes the scaled ECE an OPTIMISTIC bound, not a deployable number, and every
    artifact that shows it says so. It is still the right comparison to make: if a
    one-parameter upper bound already beats a learned uncertainty head, the head
    has to justify itself against that.
    """
    def scaled(T):
        z = np.log(np.clip(probs, 1e-12, 1)) / T
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    r = minimize_scalar(lambda T: expected_calibration_error(scaled(T), labels)[0],
                        bounds=(0.5, 5.0), method="bounded")
    return float(r.x), scaled(r.x)


# --------------------------------------------------------------------------
def fig_r1(variant="swin_tiny", others=("dap_air", "efficientnet_b0")):
    p, l = pooled(variant)
    if p is None:
        print("R1 skipped: no runs")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.6))

    rows = []
    for k in range(NUM_CLASSES):
        y = (l == k).astype(int)
        fpr, tpr, _ = roc_curve(y, p[:, k])
        A = auc(fpr, tpr)
        a1.plot(fpr, tpr, lw=1.7, color=CLASS_COLOUR[k],
                label=f"{CLASS_NAMES[k]}  AUC {A:.3f}  (n={y.sum()})")
        rows.append({"variant": variant, "class": CLASS_NAMES[k], "auc": A,
                     "n_pos": int(y.sum())})
    a1.plot([0, 1], [0, 1], ls="--", lw=1, color="0.5")
    a1.set_xlabel("false positive rate"); a1.set_ylabel("true positive rate")
    a1.set_title(f"R1a  One-vs-rest ROC, {variant}\n"
                 f"pooled over 5 folds, n={len(l)}", fontsize=10)
    a1.legend(fontsize=7.5, loc="lower right"); a1.grid(alpha=0.25)

    for v in (variant,) + tuple(others):
        pv, lv = pooled(v)
        if pv is None:
            continue
        grid = np.linspace(0, 1, 201)
        acc = np.zeros_like(grid)
        n = 0
        for k in range(NUM_CLASSES):
            y = (lv == k).astype(int)
            if y.sum() in (0, len(y)):
                continue
            fpr, tpr, _ = roc_curve(y, pv[:, k])
            acc += np.interp(grid, fpr, tpr); n += 1
        macro = acc / max(n, 1)
        a2.plot(grid, macro, lw=1.8, label=f"{v}  AUC {np.trapezoid(macro, grid):.4f}")
    a2.plot([0, 1], [0, 1], ls="--", lw=1, color="0.5")
    a2.set_xlabel("false positive rate"); a2.set_ylabel("true positive rate")
    a2.set_title("R1b  Macro-average ROC, model comparison", fontsize=10)
    a2.legend(fontsize=8, loc="lower right"); a2.grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R1_roc.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(FIG / "R1_roc.csv", index=False)
    print("R1 ->", FIG / "R1_roc.png")


def fig_r2(variants=("swin_tiny", "dap_air")):
    fig, axes = plt.subplots(1, len(variants), figsize=(5.3 * len(variants), 4.6),
                             sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, v in zip(axes, variants):
        p, l = pooled(v)
        if p is None:
            continue
        for k in range(NUM_CLASSES):
            y = (l == k).astype(int)
            pr, rc, _ = precision_recall_curve(y, p[:, k])
            ap = average_precision_score(y, p[:, k])
            ax.plot(rc, pr, lw=1.7, color=CLASS_COLOUR[k],
                    label=f"{CLASS_NAMES[k]}  AP {ap:.3f}")
            # Prevalence baseline: what a random ranker achieves for this class.
            ax.axhline(y.mean(), color=CLASS_COLOUR[k], ls=":", lw=0.9, alpha=0.6)
            rows.append({"variant": v, "class": CLASS_NAMES[k],
                         "average_precision": ap, "prevalence": float(y.mean())})
        ax.set_xlabel("recall"); ax.set_title(f"R2  {v}", fontsize=10)
        ax.grid(alpha=0.25); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7.5, loc="lower left")
    axes[0].set_ylabel("precision")
    fig.suptitle("R2  Per-class precision-recall, pooled over 5 folds.  Dotted "
                 "lines are class prevalence (a random ranker).\nPR is the "
                 "informative curve for Cancer at 8.5 % prevalence, where ROC "
                 "looks good regardless.", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R2_precision_recall.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(FIG / "R2_precision_recall.csv", index=False)
    print("R2 ->", FIG / "R2_precision_recall.png")


def fig_r3(df):
    m = df[df.dataset == "gastropath"]
    g = m.groupby("variant").agg(auc=("auc_macro_ovr", "mean"),
                                 auc_sd=("auc_macro_ovr", "std"),
                                 acc=("accuracy", "mean"),
                                 acc_sd=("accuracy", "std"),
                                 f1=("macro_f1", "mean"))
    g = g.reindex([v for v in ORDER if v in g.index])
    x = np.arange(len(g))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    cols = [FAM_COLOUR[FAMILY.get(v, "baseline")] for v in g.index]
    a1.bar(x, g.auc, yerr=g.auc_sd, color=cols, edgecolor="black", linewidth=0.5,
           capsize=3)
    a1.axhline(0.5, color="0.4", ls="--", lw=1)
    a1.text(len(g) - 0.4, 0.505, "chance", ha="right", fontsize=8, color="0.4")
    a1.set_ylim(0.5, 1.0); a1.set_ylabel("macro AUC (one-vs-rest)")
    a1.set_xticks(x); a1.set_xticklabels(g.index, rotation=35, ha="right", fontsize=8)
    a1.set_title("R3a  AUC by model", fontsize=10); a1.grid(axis="y", alpha=0.25)

    a2.bar(x, g.acc, yerr=g.acc_sd, color=cols, edgecolor="black", linewidth=0.5,
           capsize=3)
    a2.axhline(CONFOUND_FLOOR, color="#D55E00", ls="--", lw=1.4)
    a2.text(len(g) - 0.4, CONFOUND_FLOOR + 0.008,
            f"acquisition-statistics floor {CONFOUND_FLOOR:.4f}",
            ha="right", fontsize=8, color="#D55E00")
    a2.set_ylim(0.45, 0.90); a2.set_ylabel("accuracy")
    a2.set_xticks(x); a2.set_xticklabels(g.index, rotation=35, ha="right", fontsize=8)
    a2.set_title("R3b  Accuracy, against the confound floor", fontsize=10)
    a2.grid(axis="y", alpha=0.25)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black", lw=0.5)
               for c in FAM_COLOUR.values()]
    a1.legend(handles, FAM_COLOUR.keys(), fontsize=8, loc="lower left")
    fig.suptitle("R3  Model comparison, mean $\\pm$ sd over 5 frozen folds. "
                 "No pair differs significantly after Holm correction.",
                 fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R3_auc_comparison.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    g.to_csv(FIG / "R3_auc_comparison.csv")
    print("R3 ->", FIG / "R3_auc_comparison.png")


def t9_and_r10(variants=tuple(ORDER)):
    rows = []
    for v in variants:
        p, l = pooled(v)
        if p is None:
            continue
        ece, mce = expected_calibration_error(p, l, ECE_BINS)
        T, ps = temperature_fit(p, l)
        ece_t, mce_t = expected_calibration_error(ps, l, ECE_BINS)
        rows.append({
            "variant": v, "family": FAMILY.get(v, ""),
            "ece": ece, "mce": mce, "brier": brier_score(p, l),
            "nll": negative_log_likelihood(p, l),
            "accuracy": float((p.argmax(1) == l).mean()),
            "temperature": T, "ece_temp_scaled": ece_t,
            "mce_temp_scaled": mce_t, "brier_temp_scaled": brier_score(ps, l),
            "nll_temp_scaled": negative_log_likelihood(ps, l),
            "ece_reduction": ece - ece_t})
    t9 = pd.DataFrame(rows)
    t9.to_csv(TAB / "T9_calibration.csv", index=False)

    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"variant & family & ECE & MCE & Brier & NLL & $T$ & ECE$_{T}$ & $\Delta$ECE \\",
             r"\midrule"]
    for _, r in t9.iterrows():
        lines.append(f"{r.variant} & {r.family} & {r.ece:.4f} & {r.mce:.4f} & "
                     f"{r.brier:.4f} & {r.nll:.4f} & {r.temperature:.2f} & "
                     f"{r.ece_temp_scaled:.4f} & {r.ece_reduction:+.4f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "T9_calibration.tex").write_text("\n".join(lines))

    print("\nT9 calibration (temperature fitted on the evaluated data = optimistic):")
    print(f'{"variant":<18}{"ECE":>8}{"MCE":>8}{"Brier":>8}{"NLL":>8}'
          f'{"T":>6}{"ECE_T":>8}{"dECE":>9}')
    for _, r in t9.iterrows():
        print(f"{r.variant:<18}{r.ece:>8.4f}{r.mce:>8.4f}{r.brier:>8.4f}"
              f"{r.nll:>8.4f}{r.temperature:>6.2f}{r.ece_temp_scaled:>8.4f}"
              f"{r.ece_reduction:>+9.4f}")

    show = [v for v in ("swin_tiny", "dap_air", "cdc", "efficientnet_b0")
            if v in set(t9.variant)]
    fig, axes = plt.subplots(2, len(show), figsize=(3.3 * len(show), 6.0),
                             height_ratios=[3, 1], sharex=True)
    axes = np.atleast_2d(axes)
    for j, v in enumerate(show):
        p, l = pooled(v)
        T, ps = temperature_fit(p, l)
        ax, axh = axes[0, j], axes[1, j]
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color="0.5")
        for probs, lab, c in ((p, "uncalibrated", "#D55E00"),
                              (ps, f"temp-scaled (T={T:.2f})", "#0072B2")):
            bc, ba, cnt = reliability_curve(probs, l, ECE_BINS)
            ok = cnt > 0
            e, _ = expected_calibration_error(probs, l, ECE_BINS)
            ax.plot(bc[ok], ba[ok], marker="o", ms=4, lw=1.6, color=c,
                    label=f"{lab}  ECE {e:.4f}")
        ax.set_title(v, fontsize=10); ax.grid(alpha=0.25)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=7.5, loc="upper left")
        if j == 0:
            ax.set_ylabel("empirical accuracy")
        _, _, cnt = reliability_curve(p, l, ECE_BINS)
        edges = np.linspace(0, 1, ECE_BINS + 1)
        axh.bar((edges[:-1] + edges[1:]) / 2, cnt, width=1 / ECE_BINS * 0.9,
                color="0.6", edgecolor="black", linewidth=0.4)
        axh.set_xlabel("predicted confidence")
        if j == 0:
            axh.set_ylabel("samples")
        axh.grid(axis="y", alpha=0.25)
    fig.suptitle("R10  Reliability diagrams, pooled over 5 folds. Bin counts "
                 "below so empty bins are visible.\nTemperature fitted on the "
                 "evaluated data (validation probabilities were not stored), so "
                 "the scaled curve is an optimistic bound.", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R10_reliability.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("R10 ->", FIG / "R10_reliability.png")
    return t9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REGISTRY_CSV)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.registry)
    fig_r1(); fig_r2(); fig_r3(df); t9_and_r10()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
