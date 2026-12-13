"""
T5, R5, R6 - the ablation ladder as a table and two figures.

The ladder is the point of this project's experimental design, and it shows one
thing a full-model-only comparison cannot: DAP and AIR each LOSE on their own
(-0.0180 and -0.0230) but TOGETHER recover the base (-0.0009), and adding CDC
breaks it again (-0.0197). That non-additivity is the result, so R5 is laid out to
make it visible rather than to rank rows.

NO SIGNIFICANCE STARS. Of the 78 pairwise comparisons across all 13 variants, 18
look significant at raw p<0.05 and ZERO survive Holm correction; correcting only
the 12 pre-planned vs-base comparisons also leaves none. Marking raw p on a figure
would tell the reader the opposite of what the statistics say, so both p columns
appear in the table with their correction family named, and neither is starred.

R6 is a paired-line plot, not a box plot. With n=5 folds a box plot draws quartiles
from five points, which invites the reader to see structure that is not there;
paired lines show every fold and the pairing that the tests actually use.

    python Codes/src/viz/ablation_figures.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from analysis.metrics import paired_fold_tests  # noqa: E402
from contracts import PROJECT_ROOT, REGISTRY_CSV  # noqa: E402

# variant -> (DAP, AIR, CDC) switches, in ladder order.
PROPOSED_LADDER = [
    ("swin_tiny", (False, False, False)),
    ("dap", (True, False, False)),
    ("air", (False, True, False)),
    ("cdc", (False, False, True)),
    ("dap_air", (True, True, False)),
]
# The uc_swinnet family (its ablation base plus swin_attn and swin_evid_nocost)
# was deleted. Its base was bit-exact with the timm swin_tiny
# baseline on all five folds, so swin_tiny carries the same numbers and doubles as
# the ablation base - one row instead of two identical ones.
BASE = "swin_tiny"
METRICS = ["macro_f1", "accuracy", "balanced_accuracy", "auc_macro_ovr",
           "ece", "expected_cost"]
FIG_DIR = PROJECT_ROOT / "Outputs" / "figures" / "results"
TAB_DIR = PROJECT_ROOT / "Outputs" / "tables"

# Colour-blind safe (Okabe-Ito), and distinguishable in greyscale by lightness.
CB = {"swin_tiny": "#000000", "dap": "#E69F00", "air": "#56B4E9",
      "cdc": "#009E73", "dap_air": "#D55E00",
      "efficientnet_b0": "#0072B2"}


def fold_table(df, variant, metric):
    s = df[(df.variant == variant) & (df.dataset == "gastropath")]
    return s.set_index("fold")[metric].sort_index()


def build_rows(df, ladder, tick_names):
    rows, prev = [], None
    base_vals = fold_table(df, BASE, "macro_f1")
    for variant, switches in ladder:
        vals = {m: fold_table(df, variant, m) for m in METRICS}
        if vals["macro_f1"].empty:
            continue
        row = {"variant": variant, "n_folds": len(vals["macro_f1"])}
        for name, on in zip(tick_names, switches):
            row[name] = ("Y" if on else "-") if isinstance(on, bool) else on
        for m in METRICS:
            row[f"{m}_mean"] = float(vals[m].mean())
            row[f"{m}_std"] = float(vals[m].std(ddof=1)) if len(vals[m]) > 1 else np.nan

        cur = vals["macro_f1"]
        if variant == BASE:
            row.update({"delta_vs_base": 0.0, "delta_vs_prev": np.nan,
                        "t_p_raw": np.nan, "cohens_d": np.nan})
        else:
            common = cur.index.intersection(base_vals.index)
            t = paired_fold_tests(cur.loc[common].values, base_vals.loc[common].values)
            row.update({"delta_vs_base": t["mean_diff"], "t_p_raw": t["t_p"],
                        "cohens_d": t["cohens_d"],
                        "delta_vs_prev": (float(cur.mean() - prev.mean())
                                          if prev is not None else np.nan)})
        prev = cur
        rows.append(row)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    vals, idx = p[ok], np.flatnonzero(ok)
    n = len(vals)
    order = np.argsort(vals)
    running = 0.0
    adj = np.empty(n)
    for rank, j in enumerate(order):
        running = max(running, (n - rank) * vals[j])
        adj[j] = min(1.0, running)
    out[idx] = adj
    return out


def write_t5(df):
    prop = build_rows(df, PROPOSED_LADDER, ["DAP", "AIR", "CDC"])
    # Holm across the pre-planned vs-base comparisons, which are one family.
    prop["t_p_holm_within_ladder"] = holm(prop["t_p_raw"].values)
    prop["ladder"] = "proposed (DAP/AIR/CDC)"
    out = prop
    out.to_csv(TAB_DIR / "T5_ablation.csv", index=False)

    lines = [r"\begin{tabular}{llccc" + "r" * (len(METRICS) + 2) + "}", r"\toprule",
             "ladder & variant & DAP & AIR & CDC & "
             + " & ".join(m.replace("_", " ") for m in METRICS)
             + r" & $\Delta$ base & Holm $p$ \\", r"\midrule"]
    for _, r in out.iterrows():
        cells = []
        for m in METRICS:
            s = r[f"{m}_std"]
            cells.append(f"{r[f'{m}_mean']:.4f}"
                         + ("" if not np.isfinite(s) else f" $\\pm$ {s:.4f}"))
        d = "--" if r.variant == BASE else f"{r.delta_vs_base:+.4f}"
        p = ("--" if not np.isfinite(r.t_p_holm_within_ladder)
             else f"{r.t_p_holm_within_ladder:.3f}")
        tick = [str(r.get(k, "-")) for k in ("DAP", "AIR", "CDC",
                                             "component_1", "component_2",
                                             "component_3")][:3]
        lines.append(f"{r.ladder} & {r.variant} & " + " & ".join(tick) + " & "
                     + " & ".join(cells) + f" & {d} & {p} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "T5_ablation.tex").write_text("\n".join(lines))

    print("T5 written. Proposed ladder:")
    print(f'{"variant":<18}{"macro-F1":>10}{"sd":>8}{"vs base":>10}'
          f'{"vs prev":>10}{"raw p":>8}{"Holm p":>8}')
    for _, r in prop.iterrows():
        print(f"{r.variant:<18}{r.macro_f1_mean:>10.4f}{r.macro_f1_std:>8.4f}"
              f"{r.delta_vs_base:>+10.4f}"
              f"{'' if not np.isfinite(r.delta_vs_prev) else f'{r.delta_vs_prev:+10.4f}'}"
              f"{'' if not np.isfinite(r.t_p_raw) else f'{r.t_p_raw:>8.3f}'}"
              f"{'' if not np.isfinite(r.t_p_holm_within_ladder) else f'{r.t_p_holm_within_ladder:>8.3f}'}")
    return out


def fig_r5(df, out=FIG_DIR / "R5_ablation_ladder"):
    """The ladder, with the base as a reference line and the switches shown."""
    rows = build_rows(df, PROPOSED_LADDER, ["DAP", "AIR", "CDC"])
    base = float(rows.loc[rows.variant == BASE, "macro_f1_mean"].iloc[0])

    fig, (ax, axs) = plt.subplots(
        2, 1, figsize=(7.2, 5.4), height_ratios=[3, 1], sharex=True)
    x = np.arange(len(rows))
    ax.axhline(base, color="0.35", lw=1.2, ls="--", zorder=1)
    ax.annotate(f"base (swin_tiny) {base:.4f}", (len(rows) - 0.5, base),
                xytext=(0, 5), textcoords="offset points", ha="right",
                fontsize=8, color="0.35")
    ax.errorbar(x, rows.macro_f1_mean, yerr=rows.macro_f1_std, fmt="o",
                ms=7, capsize=4, lw=1.4,
                color="#333333", ecolor="0.55", zorder=3)
    for xi, (_, r) in zip(x, rows.iterrows()):
        ax.scatter([xi], [r.macro_f1_mean], s=70, zorder=4,
                   color=CB.get(r.variant, "#333333"),
                   edgecolor="black", linewidth=0.6)
        if r.variant != BASE:
            ax.annotate(f"{r.delta_vs_base:+.4f}", (xi, r.macro_f1_mean),
                        xytext=(0, -16), textcoords="offset points",
                        ha="center", fontsize=7.5)
    ax.set_ylabel("macro-F1  (mean $\\pm$ sd over 5 folds)")
    ax.set_title("R5  Ablation ladder: components are not additive", fontsize=11)
    ax.grid(axis="y", alpha=0.25)

    # Switch matrix underneath, so the reader reads the combination not the name.
    ticks = ["DAP", "AIR", "CDC"]
    for j, t in enumerate(ticks):
        for xi, (_, r) in zip(x, rows.iterrows()):
            on = r[t] == "Y"
            axs.scatter([xi], [len(ticks) - 1 - j], s=110,
                        marker="s" if on else "s",
                        color="#222222" if on else "#e8e8e8",
                        edgecolor="0.4", linewidth=0.6)
    axs.set_yticks(range(len(ticks)))
    axs.set_yticklabels(ticks[::-1], fontsize=9)
    axs.set_xticks(x)
    axs.set_xticklabels(rows.variant, rotation=20, ha="right", fontsize=9)
    axs.set_ylim(-0.6, len(ticks) - 0.4)
    axs.grid(False)
    for s in ("top", "right", "left"):
        axs.spines[s].set_visible(False)

    fig.text(0.5, -0.02,
             "DAP and AIR each lose alone yet recover the base together; adding "
             "CDC breaks it again.\nNo comparison survives Holm correction, so no "
             "row is marked significant.",
             ha="center", fontsize=8, color="0.3")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    rows.to_csv(f"{out}.csv", index=False)
    print(f"R5 -> {out}.png/.pdf/.csv")


def fig_r6(df, out=FIG_DIR / "R6_fold_wise"):
    """
    Paired lines over the 5 folds, not a box plot.

    Every model saw the same frozen folds, so the fold identity is information: a
    variant that loses on every fold is a different claim from one that loses on
    average. Box plots over n=5 hide exactly that.
    """
    variants = [v for v, _ in PROPOSED_LADDER] + ["efficientnet_b0"]
    series = {v: fold_table(df, v, "macro_f1") for v in variants}
    series = {v: s for v, s in series.items() if len(s) == 5}

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4),
                                  width_ratios=[3, 2])
    folds = sorted(next(iter(series.values())).index)
    for v, s in series.items():
        ax.plot(folds, s.loc[folds].values, marker="o", ms=5, lw=1.5,
                label=v, color=CB.get(v, "#777777"),
                zorder=5 if v in (BASE, "dap_air") else 3,
                alpha=1.0 if v in (BASE, "dap_air") else 0.75)
    ax.set_xticks(folds)
    ax.set_xlabel("fold (frozen, group-aware; identical for every model)")
    ax.set_ylabel("macro-F1")
    ax.set_title("R6a  Per-fold, paired", fontsize=10)
    ax.grid(alpha=0.25)
    # Headroom below as well as above: the legend sits bottom-left and the
    # lowest series (cdc on fold 1) otherwise runs along the axis edge.
    ax.margins(y=0.10)
    lo = min(s.min() for s in series.values())
    hi = max(s.max() for s in series.values())
    ax.set_ylim(lo - 0.10 * (hi - lo) - 0.004, hi + 0.05 * (hi - lo))
    ax.legend(fontsize=7.5, ncol=2, loc="lower left", framealpha=0.92)

    base = series[BASE]
    deltas = {v: (s - base).loc[folds].values for v, s in series.items()
              if v != BASE}
    ypos = np.arange(len(deltas))
    ax2.axvline(0, color="0.35", lw=1.2, ls="--")
    for yi, (v, d) in zip(ypos, deltas.items()):
        ax2.scatter(d, [yi] * len(d), s=32, color=CB.get(v, "#777777"),
                    edgecolor="black", linewidth=0.4, zorder=3)
        ax2.scatter([d.mean()], [yi], marker="|", s=320, color="black", zorder=4)
    ax2.set_yticks(ypos)
    ax2.set_yticklabels(list(deltas), fontsize=8.5)
    ax2.set_xlabel("macro-F1 delta vs swin_tiny (one point per fold)")
    ax2.set_title("R6b  Paired differences", fontsize=10)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("R6  Fold-wise results, n=5 paired folds "
                 "(paired lines rather than box plots: quartiles from five "
                 "points would imply structure that is not there)", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(series).to_csv(f"{out}.csv")
    print(f"R6 -> {out}.png/.pdf/.csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REGISTRY_CSV)
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.registry)
    write_t5(df)
    fig_r5(df)
    fig_r6(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
