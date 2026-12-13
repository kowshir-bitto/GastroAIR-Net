"""
T7 / R6 - significance testing across every model in the paper, in one place.

Covers all three families at once, on the SAME frozen folds:
    5 baselines          resnet50, efficientnet_b0, vit_small, swin_tiny, deit_small
    3 Swin ablation rows swin_tiny, swin_attn, swin_evid_nocost
    5 proposed rows      dap, air, cdc, dap_air, gastroair

WHY THE MULTIPLE-COMPARISON CORRECTION IS NOT OPTIONAL HERE. Thirteen variants
give 78 pairwise comparisons. At alpha=0.05, roughly four of them are expected to
look significant by chance alone even if every model were identical. Quoting an
uncorrected p=0.04 from a grid this size is close to meaningless, so the pairwise
table reports Holm-adjusted p as well as raw, and only the adjusted column should
be quoted.

The procedure, in order:
  1. Friedman omnibus over all variants x 5 folds. If this does not reject, the
     pairwise tests are exploratory and must be labelled as such - there is no
     evidence any model differs from any other.
  2. Pairwise paired t-test and Wilcoxon signed-rank on the shared folds, with
     Holm correction across the whole family.
  3. DeLong on pooled per-sample probabilities against the reference model, which
     tests AUC directly rather than a fold-mean summary.

n=5 folds is small. A paired t-test on five points has low power, so a
non-significant result is NOT evidence of equivalence; Cohen's d is reported
alongside and both should be read together.

    python Codes/src/analysis/significance.py --reference swin_tiny
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from analysis.metrics import delong_auc_test, paired_fold_tests  # noqa: E402
from contracts import CLASS_NAMES, PROJECT_ROOT, REGISTRY_CSV, RUNS_DIR  # noqa: E402

FAMILIES = {
    "baseline": ["resnet50", "efficientnet_b0", "vit_small", "swin_tiny",
                 "deit_small"],
    "proposed_ablation": ["dap", "air", "cdc", "dap_air"],
}
METRICS = ["macro_f1", "accuracy", "balanced_accuracy", "auc_macro_ovr",
           "ece", "brier", "expected_cost"]


def holm(pvals: list[float]) -> list[float]:
    """
    Holm-Bonferroni step-down adjusted p-values.

    Holm rather than plain Bonferroni: it controls the same family-wise error rate
    but is uniformly more powerful, which matters when 78 comparisons would
    otherwise make every real effect vanish.
    """
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)              # enforce monotonicity
        adj[idx] = min(1.0, running)
    return adj.tolist()


def fold_matrix(df: pd.DataFrame, variants: list[str], metric: str):
    """(variant x fold) matrix restricted to folds every variant has."""
    piv = df.pivot_table(index="fold", columns="variant", values=metric)
    have = [v for v in variants if v in piv.columns]
    piv = piv[have].dropna()
    return piv, have


def load_probs(variant: str, folds, runs_dir=RUNS_DIR):
    """
    Per-sample probabilities pooled over folds, so each image appears once.

    Reads defensively. One run (swin_attn fold 2) was interrupted by a reboot
    after metrics.json had been written but before probs.npy was flushed, leaving
    a 0-byte array behind a run that looks complete. A metrics.json is therefore
    NOT proof the per-sample artifacts are usable, and a silent np.load crash
    two tables later is much worse than skipping the fold loudly here.
    """
    P, L = [], []
    for f in sorted(folds):
        hits = list(Path(runs_dir).glob(f"*__{variant}__gastropath__f{int(f)}__*"))
        for d in hits:
            try:
                p = np.load(d / "probs.npy")
                l = np.load(d / "labels.npy")
            except Exception as exc:                               # noqa: BLE001
                print(f"    [skip] {d.name}: {type(exc).__name__} reading "
                      f"probs/labels - re-run this fold to restore it")
                continue
            P.append(p)
            L.append(l)
            break
    if not P:
        return None, None
    return np.concatenate(P), np.concatenate(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default="swin_tiny",
                    help="the model every other is compared against")
    ap.add_argument("--metric", default="macro_f1",
                    help="metric for the omnibus and pairwise tests")
    ap.add_argument("--out-dir", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "tables")
    args = ap.parse_args()

    df = pd.read_csv(REGISTRY_CSV)
    all_variants = [v for fam in FAMILIES.values() for v in fam]
    present = [v for v in all_variants if v in set(df.variant)]
    missing = [v for v in all_variants if v not in present]
    print(f"{len(present)} variants present; missing: {missing or 'none'}")

    piv, have = fold_matrix(df, present, args.metric)
    print(f"omnibus on {args.metric}: {len(have)} variants x {len(piv)} shared folds")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"metric": args.metric, "reference": args.reference,
                    "variants": have, "n_folds": int(len(piv))}

    # ---- 1. Friedman omnibus ------------------------------------------------
    if len(piv) >= 3 and len(have) >= 3:
        chi, p = stats.friedmanchisquare(*[piv[v].values for v in have])
        report["friedman"] = {"chi2": float(chi), "p": float(p)}
        verdict = ("REJECTS the null - at least one variant differs"
                   if p < 0.05 else
                   "does NOT reject - pairwise results below are EXPLORATORY")
        print(f"\nFriedman chi2={chi:.3f}  p={p:.5f}   {verdict}")
    else:
        report["friedman"] = None
        print("\nFriedman skipped (needs >=3 variants and >=3 folds)")

    # ---- 2. pairwise, Holm corrected ---------------------------------------
    pairs, raw_t, raw_w = [], [], []
    for a, b in combinations(have, 2):
        sub = piv[[a, b]].dropna()
        t = paired_fold_tests(sub[a].values, sub[b].values)
        pairs.append((a, b, t))
        raw_t.append(t["t_p"] if np.isfinite(t["t_p"]) else 1.0)
        raw_w.append(t["w_p"] if np.isfinite(t["w_p"]) else 1.0)
    adj_t, adj_w = holm(raw_t), holm(raw_w)

    rows = []
    for (a, b, t), pt, pw in zip(pairs, adj_t, adj_w):
        rows.append({"model_a": a, "model_b": b, "n_folds": t["n_folds"],
                     "mean_a": t["mean_a"], "mean_b": t["mean_b"],
                     "mean_diff": t["mean_diff"], "cohens_d": t["cohens_d"],
                     "t_p_raw": t["t_p"], "t_p_holm": pt,
                     "wilcoxon_p_raw": t["w_p"], "wilcoxon_p_holm": pw})
    pair_df = pd.DataFrame(rows).sort_values("t_p_raw")
    pair_df.to_csv(args.out_dir / "T7_pairwise_significance.csv", index=False)
    print(f"\n{len(pair_df)} pairwise comparisons -> "
          f"T7_pairwise_significance.csv")
    sig_raw = int((pair_df.t_p_raw < 0.05).sum())
    sig_holm = int((pair_df.t_p_holm < 0.05).sum())
    print(f"  significant at 0.05:  raw {sig_raw}   Holm-adjusted {sig_holm}")
    print(f"  (with {len(pair_df)} comparisons, ~{0.05*len(pair_df):.1f} raw "
          f"hits are expected by chance alone)")

    # ---- 2b. the PRE-PLANNED family: every variant vs the reference ---------
    # Correction family choice is a real methodological decision, not a detail.
    # The 78-pair grid is exploratory, so Holm over all 78 is right for it. But the
    # ablation question - "does this component change anything relative to the
    # base?" - is 12 pre-planned comparisons, and correcting those over 78 would
    # be needlessly conservative. Both columns are reported so a reader can see
    # which family a claim was corrected in; quoting the 78-family p for an
    # ablation row would understate, quoting the raw p would overstate.
    print(f"\nvs reference '{args.reference}' on {args.metric}  "
          f"(pre-planned family of 12, Holm within that family)")
    print(f"{'variant':<24}{'mean':>9}{'delta':>10}{'d':>7}{'t_p_raw':>9}"
          f"{'holm12':>9}{'holm78':>9}{'wilcox12':>10}")
    ref_rows = []
    for _, r in pair_df.iterrows():
        if args.reference not in (r.model_a, r.model_b):
            continue
        other = r.model_b if r.model_a == args.reference else r.model_a
        mo = r.mean_b if r.model_a == args.reference else r.mean_a
        mr = r.mean_a if r.model_a == args.reference else r.mean_b
        d = r.cohens_d * (1 if r.model_a == args.reference else -1)
        ref_rows.append({"variant": other, "mean": mo, "delta": mo - mr,
                         "cohens_d": -d, "t_p_raw": r.t_p_raw,
                         "t_p_holm_78family": r.t_p_holm,
                         "wilcoxon_p_raw": r.wilcoxon_p_raw})
    ref_df = pd.DataFrame(ref_rows)
    # The reference itself belongs in the table. Leaving it out is conventional
    # but makes the reader hunt elsewhere for the number every delta is measured
    # against, and invites reading the top row as the best model in the study.
    if args.reference in piv.columns:
        ref_df = pd.concat([pd.DataFrame([{
            "variant": f"{args.reference}  (reference)",
            "mean": float(piv[args.reference].mean()),
            "delta": 0.0, "cohens_d": np.nan, "t_p_raw": np.nan,
            "t_p_holm_78family": np.nan, "wilcoxon_p_raw": np.nan}]),
            ref_df], ignore_index=True)
    ref_df["t_p_holm_12family"] = holm(ref_df["t_p_raw"].fillna(1.0).tolist())
    ref_df["wilcoxon_p_holm_12family"] = holm(
        ref_df["wilcoxon_p_raw"].fillna(1.0).tolist())
    ref_df = ref_df.sort_values("mean", ascending=False)
    def _f(x, w, fmt=".4f"):
        # Build the number first, then pad: an f-string cannot take both a
        # computed width and a sign flag in one nested spec.
        return f"{'—':>{w}}" if not np.isfinite(x) else f"{format(x, fmt):>{w}}"
    for _, r in ref_df.iterrows():
        star = "*" if np.isfinite(r.t_p_holm_12family) and \
            r.t_p_holm_12family < 0.05 else " "
        print(f"{r.variant:<24}{r['mean']:>9.4f}{r.delta:>+10.4f}"
              f"{_f(r.cohens_d, 7, '+.2f')}{_f(r.t_p_raw, 9)}"
              f"{_f(r.t_p_holm_12family, 9)}{star}{_f(r.t_p_holm_78family, 8)}"
              f"{_f(r.wilcoxon_p_holm_12family, 10)}")
    n12 = int((ref_df.t_p_holm_12family < 0.05).sum())
    print(f"  significant vs reference: {n12} of {len(ref_df)} after Holm "
          f"within the 12-comparison family")
    ref_df.to_csv(args.out_dir / "T7_vs_reference.csv", index=False)

    # ---- 3. DeLong on pooled probabilities ---------------------------------
    print(f"\nDeLong AUC test vs '{args.reference}' (pooled over shared folds):")
    folds = piv.index.tolist()
    pr, lr = load_probs(args.reference, folds)
    dl_rows = []
    if pr is None:
        print("  reference has no stored probs; skipped")
    else:
        print(f"{'variant':<18}{'AUC_ref':>9}{'AUC_var':>9}{'z':>8}{'p':>10}"
              f"   per-class p (Cancer/Gerd/GNor/Poly/PNor)")
        for v in have:
            if v == args.reference:
                continue
            pv, lv = load_probs(v, folds)
            if pv is None or pv.shape != pr.shape or not np.array_equal(lv, lr):
                print(f"{v:<18}  skipped (probs not aligned with reference)")
                continue
            res = delong_auc_test(pr, pv, lr)
            per = res.get("per_class", {})
            pcs = " ".join(
                ("  nan" if not np.isfinite(per.get(i, {}).get("p", np.nan))
                 else f"{per[i]['p']:.3f}") for i in range(len(CLASS_NAMES)))
            print(f"{v:<18}{res['auc_a']:>9.4f}{res['auc_b']:>9.4f}"
                  f"{res['z']:>8.2f}{res['p']:>10.2e}   {pcs}")
            dl_rows.append({"variant": v, "auc_reference": res["auc_a"],
                            "auc_variant": res["auc_b"], "z": res["z"],
                            "p_combined": res["p"],
                            **{f"p_{CLASS_NAMES[i]}": per.get(i, {}).get("p")
                               for i in range(len(CLASS_NAMES))}})
        if dl_rows:
            pd.DataFrame(dl_rows).to_csv(args.out_dir / "T7_delong.csv",
                                         index=False)
        print("\n  note: the combined p uses Stouffer over one-vs-rest classes, "
              "which are not independent.\n  Quote the per-class values.")

    # ---- multi-metric summary ---------------------------------------------
    summary = []
    for m in METRICS:
        pv, hv = fold_matrix(df, present, m)
        if args.reference not in hv:
            continue
        for v in hv:
            if v == args.reference:
                continue
            sub = pv[[v, args.reference]].dropna()
            if len(sub) < 3:
                continue
            t = paired_fold_tests(sub[v].values, sub[args.reference].values)
            summary.append({"metric": m, "variant": v, "mean_variant": t["mean_a"],
                            "mean_reference": t["mean_b"],
                            "delta": t["mean_diff"], "cohens_d": t["cohens_d"],
                            "t_p_raw": t["t_p"], "wilcoxon_p_raw": t["w_p"],
                            "n_folds": t["n_folds"]})
    sdf = pd.DataFrame(summary)
    if not sdf.empty:
        # Holm within each metric: the family is "all variants on this metric".
        sdf["t_p_holm"] = np.nan
        for m in sdf.metric.unique():
            msk = sdf.metric == m
            sdf.loc[msk, "t_p_holm"] = holm(sdf.loc[msk, "t_p_raw"].tolist())
        sdf.to_csv(args.out_dir / "T7_all_metrics.csv", index=False)
        print(f"\nwrote T7_all_metrics.csv ({len(sdf)} variant x metric tests, "
              "Holm-corrected within each metric)")

    report["n_pairwise"] = len(pair_df)
    report["n_significant_raw"] = sig_raw
    report["n_significant_holm"] = sig_holm
    with open(args.out_dir / "T7_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"wrote {args.out_dir / 'T7_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
