"""
T14 - the proposed model against every baseline on GastroVision, both protocols.

Why this is a separate table from T12
-------------------------------------
analysis/external_stats.py aligns every run onto one common sample index so
McNemar and the paired bootstrap can pair row i of model A with row i of model B.
That is the right thing to do, and it means the two protocols cannot be in the
same aligned family: zero-shot scores all 3,383 mapped images, while fine-tune
holds out 677 of them for test. Whichever protocol the aligner locks onto, the
other is dropped with a `[drop]` line. Running it twice gets both sets of numbers
but leaves them in two overwritten copies of one file.

So T14 handles each protocol as its own family and reports both, with two
different tests because they answer two different questions:

  fold-level paired t / Wilcoxon over the 5 fold-checkpoints
      Treats a fold as the unit. n=5, so it is badly underpowered - it will call
      almost everything a tie - but it is the test that respects the fact that
      the five checkpoints are five models.

  sample-level McNemar over the shared test images
      Treats an image as the unit, using the fold-averaged probability as the
      model's single prediction. n is 3,383 or 677, so it has real power, and for
      a single external test set it is the standard test. It cannot see
      between-fold variability, which is exactly what the fold-level test is for.

Both are Holm-corrected within their own family of five comparisons, and both are
reported. Quoting whichever came out smaller would be the whole problem.

    python Codes/scripts/build_t14_external_headtohead.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))

from analysis.significance import holm  # noqa: E402
from contracts import CLASS_NAMES, REGISTRY_CSV, RUNS_DIR  # noqa: E402

TAB = ROOT / "Outputs" / "tables"
REFERENCE = "dap_air"
PROTOCOLS = {"zeroshot": "zero-shot (generalisation)",
             "finetune50": "fine-tuned 50 epochs (adaptation)"}


def fold_probs(variant: str) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Mean probability over the five fold-checkpoints, plus labels.

    Averaging the five checkpoints gives one prediction per image, which is what
    a sample-level test needs. It also discards between-fold spread, which is why
    the fold-level test below reads per-fold metrics instead of these.
    """
    P, L = [], []
    for d in sorted(RUNS_DIR.glob(f"*__{variant}__gastrovision__f*__s*")):
        try:
            P.append(np.load(d / "probs.npy").astype(np.float64))
            L.append(np.load(d / "labels.npy"))
        except Exception:                                          # noqa: BLE001
            continue
    if not P:
        return None
    n = {len(p) for p in P}
    if len(n) != 1:
        print(f"  {variant}: fold test sets differ in size {sorted(n)} - "
              f"cannot average, skipped")
        return None
    # Labels must agree across folds or the rows are not the same images.
    if not all(np.array_equal(L[0], l) for l in L[1:]):
        print(f"  {variant}: fold label vectors disagree - not a shared index, "
              f"skipped")
        return None
    return np.mean(P, axis=0), L[0]


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple[int, int, float]:
    """
    Exact McNemar on the discordant pairs.

    b = A right / B wrong, c = A wrong / B right. Under the null the split is
    Binomial(b+c, 0.5). The exact form is used rather than the chi-square
    approximation because b+c here is sometimes under 30.
    """
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    p = float(stats.binomtest(b, b + c, 0.5).pvalue)
    return b, c, p


def macro_f1(probs: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y, probs.argmax(1), average="macro",
                          labels=range(len(CLASS_NAMES)), zero_division=0))


def build(protocol: str, reg: pd.DataFrame) -> pd.DataFrame:
    suffix = f"_{protocol}"
    ext = reg[(reg.dataset == "gastrovision")
              & reg.variant.str.endswith(suffix)]
    if ext.empty:
        print(f"  {protocol}: no runs")
        return pd.DataFrame()

    ref_variant = f"{REFERENCE}{suffix}"
    if ref_variant not in set(ext.variant):
        print(f"  {protocol}: no {ref_variant} - nothing to compare against")
        return pd.DataFrame()

    # ---------------------------------------------- fold-level
    piv = ext.pivot_table(index="fold", columns="variant", values="macro_f1")
    others = [c for c in piv.columns if c != ref_variant]

    # ---------------------------------------------- sample-level
    sample = {}
    for v in piv.columns:
        got = fold_probs(v)
        if got is not None:
            probs, y = got
            sample[v] = (probs.argmax(1) == y, macro_f1(probs, y))

    rows = []
    ref_fold = piv[ref_variant].values
    for v in others:
        a, b = ref_fold, piv[v].values
        ok = ~(np.isnan(a) | np.isnan(b))
        t_p = float(stats.ttest_rel(a[ok], b[ok]).pvalue) if ok.sum() > 1 else np.nan
        w_p = (float(stats.wilcoxon(a[ok], b[ok]).pvalue)
               if ok.sum() > 1 and np.any(a[ok] != b[ok]) else np.nan)
        # Fold-level win count: how many of the 5 folds the proposed model won.
        # With n=5 the p-value is nearly uninformative, but 5/5 versus 3/5 is not.
        wins = int(np.sum(a[ok] > b[ok]))

        r = {"protocol": protocol, "variant": v.replace(suffix, ""),
             "n_folds": int(ok.sum()),
             "macro_f1_mean": round(float(b[ok].mean()), 4),
             "macro_f1_sd": round(float(b[ok].std(ddof=1)), 4) if ok.sum() > 1 else np.nan,
             "reference_mean": round(float(a[ok].mean()), 4),
             "delta": round(float(a[ok].mean() - b[ok].mean()), 4),
             "folds_won_by_reference": f"{wins}/{int(ok.sum())}",
             "fold_t_p": t_p, "fold_wilcoxon_p": w_p}

        if v in sample and ref_variant in sample:
            n01, n10, p = mcnemar(sample[ref_variant][0], sample[v][0])
            r.update({"n_test_images": int(len(sample[v][0])),
                      "mcnemar_ref_right_other_wrong": n01,
                      "mcnemar_ref_wrong_other_right": n10,
                      "sample_mcnemar_p": p,
                      "delta_pooled_macro_f1": round(
                          sample[ref_variant][1] - sample[v][1], 4)})
        rows.append(r)

    df = pd.DataFrame(rows)
    # Holm within this protocol's family of comparisons, per test. Correcting
    # across protocols as well would be wrong: they are two separate questions,
    # not ten shots at one.
    for col, out in (("fold_t_p", "fold_t_p_holm"),
                     ("fold_wilcoxon_p", "fold_wilcoxon_p_holm"),
                     ("sample_mcnemar_p", "sample_mcnemar_p_holm")):
        if col in df.columns and df[col].notna().any():
            vals = df[col].fillna(1.0).tolist()
            df[out] = [round(v, 5) for v in holm(vals)]
    return df.sort_values("delta", ascending=False).reset_index(drop=True)


def main() -> int:
    reg = pd.read_csv(REGISTRY_CSV)
    parts = []
    for protocol, label in PROTOCOLS.items():
        print(f"=== {label} ===")
        d = build(protocol, reg)
        if d.empty:
            continue
        show = ["variant", "macro_f1_mean", "delta", "folds_won_by_reference",
                "fold_t_p", "fold_t_p_holm", "sample_mcnemar_p",
                "sample_mcnemar_p_holm"]
        print(d[[c for c in show if c in d.columns]].to_string(index=False))
        ref = d.reference_mean.iloc[0]
        n_better = int((d.delta > 0).sum())
        sig = (int((d.sample_mcnemar_p_holm < 0.05).sum())
               if "sample_mcnemar_p_holm" in d.columns else 0)
        sig_fold = (int((d.fold_t_p_holm < 0.05).sum())
                    if "fold_t_p_holm" in d.columns else 0)
        print(f"\n  {REFERENCE} = {ref:.4f}; ahead of {n_better}/{len(d)} "
              f"baselines on the mean.")
        print(f"  significant after Holm: {sig}/{len(d)} sample-level, "
              f"{sig_fold}/{len(d)} fold-level.")
        if sig_fold == 0 and sig > 0:
            print("  The two disagree because n differs: 5 folds against "
                  f"{int(d.n_test_images.iloc[0])} images. Report both.")
        print()
        parts.append(d)

    if not parts:
        print("nothing built")
        return 1
    t14 = pd.concat(parts, ignore_index=True)
    t14.to_csv(TAB / "T14_external_headtohead.csv", index=False)

    def esc(s):
        return str(s).replace("_", r"\_")

    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"protocol & model & macro-F1 & $\Delta$ & folds won & "
             r"fold $p_{\mathrm{Holm}}$ & sample $p_{\mathrm{Holm}}$ \\",
             r"\midrule"]
    for protocol, label in PROTOCOLS.items():
        sub = t14[t14.protocol == protocol]
        if sub.empty:
            continue
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{esc(label)}}}}} \\\\")
        lines.append(f"& {esc(REFERENCE)} (proposed) & "
                     f"{sub.reference_mean.iloc[0]:.4f} & -- & -- & -- & -- "
                     + r"\\")
        for _, r in sub.iterrows():
            fp = r.get("fold_t_p_holm")
            sp = r.get("sample_mcnemar_p_holm")
            star = r"$^{*}$" if (pd.notna(sp) and sp < 0.05) else ""
            lines.append(
                f"& {esc(r.variant)} & {r.macro_f1_mean:.4f} & "
                f"{r.delta:+.4f} & {r.folds_won_by_reference} & "
                f"{'--' if pd.isna(fp) else f'{fp:.3f}'} & "
                f"{'--' if pd.isna(sp) else f'{sp:.4f}'}{star} " + r"\\")
        lines.append(r"\midrule")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}",
                          r"\vspace{2pt}\\ \footnotesize",
                          r"$\Delta$ is the proposed model's macro-F1 minus the "
                          r"baseline's, so positive favours the proposed model. "
                          r"Fold-level $p$ is a paired $t$-test over 5 "
                          r"fold-checkpoints; sample-level $p$ is exact McNemar "
                          r"over the shared test images. Both Holm-corrected "
                          r"within their protocol. $^{*}$ significant at 0.05 "
                          r"after correction. The fold-level test is "
                          r"underpowered at $n=5$ and is reported so that is "
                          r"visible, not hidden."]
    (TAB / "T14_external_headtohead.tex").write_text("\n".join(lines))
    print(f"-> {TAB/'T14_external_headtohead.csv'}")
    print(f"-> {TAB/'T14_external_headtohead.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
