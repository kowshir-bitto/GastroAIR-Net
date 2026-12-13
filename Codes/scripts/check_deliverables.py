"""
Coverage audit: does every planned figure and table exist, and is it backed by data?

Checks three things a directory listing does not:
  1. the artifact exists at all;
  2. it has a sibling .csv/.json holding the numbers behind it, so a reader can
     check the plot against the data rather than trusting the pixels;
  3. it is not a stub - a 6 kB PNG is usually an axis frame with a failed draw
     inside it, and those pass an existence check silently.

Writes Outputs/FIGURES_INDEX.md, which is what makes the result set auditable:
every artifact, what it shows, and the command that regenerates it.

    python Codes/scripts/check_deliverables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "Outputs" / "figures"
TAB = ROOT / "Outputs" / "tables"
MIN_PNG_BYTES = 25_000          # anything smaller is almost certainly a stub

# id -> (what it shows, glob under Outputs/, regenerating command)
PLAN = {
    # ---- data ----
    "D1": ("Per-class sample grid at the 10/50/90th blur percentile",
           "figures/data/D1_*.png", "viz/data_model_figures.py --only d1"),
    "D2": ("Before/after data cleaning",
           None, "N/A - no images were filtered, so there is no before/after"),
    "D3": ("Before/after CLAHE and gray-world white balance",
           "figures/data/D3_*.png", "written during S1"),
    "D4": ("Class distribution and the loss weights actually used",
           "figures/data/D4_*.png", "viz/data_model_figures.py --only d4"),
    "D5": ("Augmentation draws from the real train pipeline",
           "figures/data/D5_*.png", "viz/data_model_figures.py --only d5"),
    "D6": ("Preprocessing pipeline, including the paths not taken",
           "figures/data/D6_*.png", "viz/data_model_figures.py --only d6"),
    # ---- model ----
    "M1": ("GastroAIR-Net: trunk, DAP, AIR, CDC and where each acts",
           "figures/model/M1_*.png", "viz/data_model_figures.py --only m1"),
    "M2": ("Mamba/SSM block",
           None, "N/A - backbone pivoted away from Vision Mamba"),
    "M3": ("Class-aware cross-attention (rejected variant)",
           "figures/model/M3_*.png", "viz/data_model_figures.py --only m3m4"),
    "M4": ("Evidential head and uncertainty (rejected variant)",
           "figures/model/M3_*.png", "viz/data_model_figures.py --only m3m4"),
    "M5": ("Baseline architectures, params and GFLOPs measured not quoted",
           "figures/model/M5_*.png", "viz/data_model_figures.py --only m5"),
    # ---- results ----
    "R1": ("ROC, one-vs-rest per class and macro across models",
           "figures/results/R1_*.png", "viz/curve_figures.py"),
    "R2": ("Precision-recall per class, with prevalence baselines",
           "figures/results/R2_*.png", "viz/curve_figures.py"),
    "R3": ("AUC and accuracy by model, against the confound floor",
           "figures/results/R3_*.png", "viz/curve_figures.py"),
    "R4": ("Confusion matrices, row-normalised with counts",
           "figures/results/R4_*.png", "viz/confusion.py"),
    "R5": ("Ablation ladder with the component switch matrix",
           "figures/results/R5_*.png", "viz/ablation_figures.py"),
    "R6": ("Fold-wise paired lines and paired differences",
           "figures/results/R6_*.png", "viz/ablation_figures.py"),
    "R7": ("Attribution per class: Grad-CAM, Grad-CAM++, SHAP, LIME",
           "figures/results/R7_xai_per_class.png", "viz/xai.py"),
    "R7b": ("Attribution on the external datasets",
            "figures/results/R7b_*.png", "viz/xai_external.py"),
    "R7c": ("Deletion/insertion faithfulness curves vs a random control",
            "figures/results/R7c_*.png", "viz/xai_external.py"),
    "R8": ("Cross-dataset transfer: macro-F1 beside AUC",
           "figures/results/R8_*.png", "viz/analysis_figures.py --only r8"),
    "R9": ("Accuracy against compute, bubble area = parameters",
           "figures/results/R9_*.png", "viz/analysis_figures.py --only t8r9"),
    "R10": ("Reliability diagrams, uncalibrated vs temperature-scaled",
            "figures/results/R10_*.png", "viz/curve_figures.py"),
    "R11": ("Embeddings, plus acquisition-recovery R^2 per descriptor",
            "figures/results/R11_*.png", "viz/analysis_figures.py --only r11"),
    "R12": ("Highest-confidence errors grouped by systematic confusion",
            "figures/results/R12_*.png", "viz/analysis_figures.py --only r12"),
    "curves": ("Training dynamics with the 60-epoch cap marked",
               "figures/results/curves_*.png", "viz/curves.py"),
    # ---- tables ----
    "T1": ("Preprocessing steps and parameters", "tables/T1_*.csv",
           "in the Excel workbook; scripts/build_tables.py"),
    "T2": ("Hyperparameters per distinct config", "tables/T2_*.csv",
           "in the Excel workbook; scripts/build_tables.py"),
    "T3": ("Per-class precision/recall/F1/AUC, proposed model",
           "tables/T3_*.csv", "scripts/build_tables.py"),
    "T4": ("Overall model comparison", "tables/T4_*.csv",
           "scripts/build_tables.py"),
    "T5": ("Ablation ladder with deltas and corrected p",
           "tables/T5_*.csv", "viz/ablation_figures.py"),
    "T6": ("Cross-dataset results and the external label mapping",
           "tables/T6_*.csv", "scripts/build_tables.py"),
    "T7": ("Pairwise significance, vs-reference, DeLong, all metrics",
           "tables/T7_*.csv", "analysis/significance.py"),
    "T8": ("Efficiency, with the latency-comparability flag",
           "tables/T8_*.csv", "viz/analysis_figures.py --only t8r9"),
    "T9": ("Calibration, uncalibrated and temperature-scaled",
           "tables/T9_*.csv", "viz/curve_figures.py"),
    "T10": ("SOTA literature comparison", "tables/T10_*.csv",
            "MANUAL - literature numbers must be entered by hand"),
    "T11": ("XAI faithfulness, aggregate and per image",
            "tables/T11_*.csv", "viz/xai_external.py"),
    "T12": ("External statistics: McNemar, bootstrap, confound probe",
            "tables/T12_*.csv", "analysis/external_stats.py"),
    "T13": ("Time and space complexity: asymptotic, train vs inference, "
            "measured", "tables/T13_*.csv",
            "scripts/build_t13_complexity.py"),
    "T14": ("External head-to-head, both protocols, fold- and sample-level "
            "tests", "tables/T14_*.csv",
            "scripts/build_t14_external_headtohead.py"),
}


def main() -> int:
    out = ROOT / "Outputs"
    rows, missing, stubs, undocumented = [], [], [], []

    for key, (what, pattern, cmd) in PLAN.items():
        if pattern is None:
            rows.append((key, what, "n/a", cmd, ""))
            continue
        hits = sorted(out.glob(pattern))
        if not hits:
            missing.append(key)
            rows.append((key, what, "MISSING", cmd, ""))
            continue
        f = hits[0]
        size = f.stat().st_size
        flag = ""
        if f.suffix == ".png" and size < MIN_PNG_BYTES:
            stubs.append(f"{key} ({size//1024} kB)")
            flag = "stub?"
        # A figure should have its numbers beside it.
        sibs = [p for p in f.parent.glob(f"{f.stem}.*")
                if p.suffix in (".csv", ".json")]
        if f.suffix == ".png" and not sibs:
            undocumented.append(key)
            flag = (flag + " no-data").strip()
        # Show bytes below 1 kB: integer-dividing by 1024 rendered a perfectly
        # good 688-byte table as "0 kB" and sent me looking for a bug that was
        # in this line rather than in the table.
        human = f"{size} B" if size < 1024 else f"{size//1024} kB"
        rows.append((key, what, f"{len(hits)} file(s), {human}", cmd, flag))

    w = max(len(r[0]) for r in rows)
    print(f"{'id':<{w}}  {'status':<22}  what")
    print("-" * 96)
    for key, what, status, cmd, flag in rows:
        mark = "  <-- " + flag if flag else ""
        print(f"{key:<{w}}  {status:<22}  {what[:58]}{mark}")

    print("\nsummary")
    have = sum(1 for r in rows if r[2] not in ("MISSING", "n/a"))
    print(f"  present     {have}/{len([r for r in rows if r[2] != 'n/a'])}")
    print(f"  n/a         {[r[0] for r in rows if r[2] == 'n/a']}")
    print(f"  MISSING     {missing or 'none'}")
    print(f"  stub-sized  {stubs or 'none'}")
    print(f"  no sibling data file  {undocumented or 'none'}")

    md = ["# Figures and tables index", "",
          f"Audited by `Codes/scripts/check_deliverables.py`. "
          f"{have} of {len([r for r in rows if r[2] != 'n/a'])} planned artifacts "
          f"present.", "",
          "Every figure is generated from `Outputs/runs/*/` and "
          "`Outputs/registry.csv` only — no model is loaded to draw a plot, and "
          "no metric is recomputed that `analysis/metrics.py` already defines.",
          "", "| id | what it shows | status | regenerate with |",
          "| --- | --- | --- | --- |"]
    for key, what, status, cmd, flag in rows:
        md.append(f"| **{key}** | {what} | {status}{' — ' + flag if flag else ''} "
                  f"| `{cmd}` |")
    md += ["", "## Standing caveats", "",
           "- **T8 latency is not comparable across rows.** Some variants were "
           "timed while the GPU was shared; two variants with identical GFLOPs "
           "differ 1.47x purely from contention. Re-measure on an idle GPU before "
           "quoting.",
           "- **T10 is manual.** Literature numbers use different datasets and "
           "splits and are mostly not leakage-controlled; say so in the table.",
           "- **External `±` is model spread, not a confidence interval** — five "
           "fold-checkpoints on one test set are five models on one sample.",
           "- **GastroVision is cleaner, not unseen** — one of its two centres "
           "is also the source of the HyperKvasir data used for DAP "
           "pretraining, and no image-level overlap check has been run.",
           ]
    (out / "FIGURES_INDEX.md").write_text("\n".join(md))
    print(f"\nwrote {out / 'FIGURES_INDEX.md'}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
