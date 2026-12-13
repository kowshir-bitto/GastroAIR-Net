"""
Re-score the zero-shot external runs on the SAME test images the fine-tuned runs
were scored on, so the two protocols are actually comparable.

THE PROBLEM THIS FIXES. Zero-shot evaluates on every mapped external image
(GastroVision: 3,383) because nothing was trained, so nothing had to be held out.
Fine-tuning must hold out a split, so it scores only its own test set (677). Quoting
"0.4416 zero-shot -> 0.7370 fine-tuned" compares two different test sets, and worse:
2,029 of the images in the zero-shot denominator are images the fine-tuned model
trained on. The gain is inflated by an unknown amount.

The fix needs no retraining. Zero-shot probs.npy and sample_ids.csv are stored, so
the rows belonging to the fine-tune test split can simply be selected and the
metrics recomputed on exactly those images.

Writes Outputs/tables/T6_protocol_comparison.csv - both protocols, same images.

    python Codes/scripts/align_zeroshot_to_finetune.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))
from analysis.metrics import compute_all  # noqa: E402
from contracts import CLASS_NAMES, COST_MATRIX, RUNS_DIR  # noqa: E402

PAIRS = [
    ("gastrovision", "dap_air_zeroshot", "dap_air_finetune50"),
]


def load(run_dir: Path):
    return (np.load(run_dir / "probs.npy").astype(np.float64),
            np.load(run_dir / "labels.npy"),
            pd.read_csv(run_dir / "sample_ids.csv")["relpath"].tolist())


def main() -> int:
    rows = []
    for dataset, zs_variant, ft_variant in PAIRS:
        print(f"=== {dataset}")
        for fold in range(5):
            zs = list(RUNS_DIR.glob(f"*__{zs_variant}__{dataset}__f{fold}__*"))
            ft = list(RUNS_DIR.glob(f"*__{ft_variant}__{dataset}__f{fold}__*"))
            if not zs or not ft:
                print(f"  fold {fold}: missing run, skipped")
                continue
            zp, zl, zr = load(zs[0])
            fp, fl, fr = load(ft[0])

            # Select the zero-shot rows whose relpath is in the fine-tune test set.
            idx = {r: i for i, r in enumerate(zr)}
            keep = [idx[r] for r in fr if r in idx]
            if len(keep) != len(fr):
                print(f"  fold {fold}: only {len(keep)}/{len(fr)} fine-tune test "
                      f"images found in the zero-shot run - the two runs do not "
                      f"share a label mapping, not comparing")
                continue
            zp_a, zl_a = zp[keep], zl[keep]
            assert np.array_equal(zl_a, fl), "label mismatch after alignment"

            m_zs_all = compute_all(zp, zl, COST_MATRIX)
            m_zs = compute_all(zp_a, zl_a, COST_MATRIX)
            m_ft = compute_all(fp, fl, COST_MATRIX)

            # Paired on the same images, so McNemar is the right test here.
            zc = zp_a.argmax(1) == zl_a
            fc = fp.argmax(1) == fl
            b = int((zc & ~fc).sum())          # zero-shot right, fine-tune wrong
            c = int((~zc & fc).sum())          # fine-tune right, zero-shot wrong
            from scipy import stats as st
            mc = st.binomtest(b, b + c, 0.5) if (b + c) else None

            rows.append({
                "dataset": dataset, "fold": fold, "n_test": len(fl),
                "n_zeroshot_full": len(zl),
                "zeroshot_full_macro_f1": m_zs_all["macro_f1"],
                "zeroshot_aligned_macro_f1": m_zs["macro_f1"],
                "finetune_macro_f1": m_ft["macro_f1"],
                "zeroshot_aligned_acc": m_zs["accuracy"],
                "finetune_acc": m_ft["accuracy"],
                "zeroshot_aligned_auc": m_zs["auc_macro_ovr"],
                "finetune_auc": m_ft["auc_macro_ovr"],
                "mcnemar_b_zs_only": b, "mcnemar_c_ft_only": c,
                "mcnemar_p": (mc.pvalue if mc else np.nan)})
            print(f"  fold {fold}: n={len(fl):>4}  zero-shot "
                  f"{m_zs['macro_f1']:.4f} (full set {m_zs_all['macro_f1']:.4f})  "
                  f"-> fine-tune {m_ft['macro_f1']:.4f}   McNemar p="
                  f"{mc.pvalue:.2e}" if mc else "")

    if not rows:
        print("nothing to compare")
        return 1
    df = pd.DataFrame(rows)
    out = ROOT / "Outputs" / "tables" / "T6_protocol_comparison.csv"
    df.to_csv(out, index=False)

    print("\nsummary, both protocols on the SAME test images")
    print(f'{"dataset":<14}{"n":>6}{"zs full":>10}{"zs aligned":>12}'
          f'{"fine-tune":>11}{"gain":>9}{"McNemar p":>12}')
    for ds, g in df.groupby("dataset"):
        gain = g.finetune_macro_f1.mean() - g.zeroshot_aligned_macro_f1.mean()
        print(f'{ds:<14}{int(g.n_test.mean()):>6}'
              f'{g.zeroshot_full_macro_f1.mean():>10.4f}'
              f'{g.zeroshot_aligned_macro_f1.mean():>12.4f}'
              f'{g.finetune_macro_f1.mean():>11.4f}{gain:>+9.4f}'
              f'{g.mcnemar_p.median():>12.2e}')
    print(f"\nwrote {out}")
    print("\n'zs full' is the number on all mapped images and is NOT comparable to "
          "the fine-tune column;\n'zs aligned' is the same model on the same test "
          "images and is the honest baseline for the gain.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
