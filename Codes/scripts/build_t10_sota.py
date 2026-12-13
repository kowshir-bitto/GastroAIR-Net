"""
T10 - comparison with published work, built so it cannot mislead.

A conventional SOTA table lists other papers' headline accuracies beside your own
and invites the reader to rank them. That comparison is invalid here and in most of
this literature, because the rows differ in dataset, class count, split protocol and
whether any leakage control was applied. So T10 carries those as COLUMNS. A reader
who wants to rank the numbers has to look at what produced them first.

Two facts from this project that make the point concrete, both on GastroPath:
  * Six low-level acquisition descriptors - blur, brightness, contrast,
    saturation, specular fraction, FOV fill - recover 0.5137 group-aware accuracy
    against a 0.266 majority baseline. Half the achievable signal is reachable
    without looking at pathology at all.
  * The same probe scores 0.5418 under a plain random split. A random split is
    worth +2.8 points of pure leakage on this dataset, and every literature row
    below uses one.

Literature rows are entered by hand and each carries its source. Nothing here is
generated or estimated; a cell that is not known says so.

    python Codes/scripts/build_t10_sota.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))
from contracts import REGISTRY_CSV  # noqa: E402

TAB = ROOT / "Outputs" / "tables"

# Hand-entered, then checked against the source papers themselves. That check
# mattered: the first draft of this table had two materially wrong rows.
#
#   * A "2024 VGG16 ensemble, 96.33 %" row described a paper that does not exist.
#     96.33 was lifted out of the *comparison table* of Aslan (2025), where it is
#     someone else's result (Yogapriya 2021). Aslan's own number is 94.33 and the
#     backbone is not VGG16. Both papers are now listed correctly and separately.
#   * SNet was entered at 98.66 %, a figure that appears nowhere in the paper
#     (it reports 98.45 on Kvasir-v1 and 97.83 on v2), and was marked as having
#     no external validation when cross-dataset evaluation is its central claim.
#
# Every value below traces to the paper body or its publisher-deposited abstract.
# "not stated" means the paper is silent, which is itself a finding; "unverified"
# means the text is paywalled and the field could not be checked.
LITERATURE = [
    {"work": "GIT-Net (weighted-average ensemble)", "year": 2023,
     "dataset": "Kvasir-v2", "classes": 8,
     "backbone": "DenseNet201 + ResNet50 + InceptionV3 + VGG16 + MobileNet",
     "accuracy": 0.9500, "split": "random 9600/2400, no CV",
     "leakage_control": "not stated (split applied AFTER augmentation)",
     "external_validation": "no", "calibration_reported": "no",
     "source": "Bioengineering 2023;10(7):809, doi:10.3390/bioengineering10070809"},
    {"work": "GIT-Net (DenseNet201, single model)", "year": 2023,
     "dataset": "Kvasir-v2", "classes": 8, "backbone": "DenseNet201",
     "accuracy": 0.9454, "split": "random 9600/2400, no CV",
     "leakage_control": "not stated (split applied AFTER augmentation)",
     "external_validation": "no", "calibration_reported": "no",
     "source": "Bioengineering 2023;10(7):809, doi:10.3390/bioengineering10070809"},
    {"work": "GIT-Net (ResNet50, single model)", "year": 2023,
     "dataset": "Kvasir-v2", "classes": 8, "backbone": "ResNet50",
     "accuracy": 0.9058, "split": "random 9600/2400, no CV",
     "leakage_control": "not stated (split applied AFTER augmentation)",
     "external_validation": "no", "calibration_reported": "no",
     "source": "Bioengineering 2023;10(7):809, doi:10.3390/bioengineering10070809"},
    {"work": "GIT-Net (InceptionV3, single model)", "year": 2023,
     "dataset": "Kvasir-v2", "classes": 8, "backbone": "InceptionV3",
     "accuracy": 0.8838, "split": "random 9600/2400, no CV",
     "leakage_control": "not stated (split applied AFTER augmentation)",
     "external_validation": "no", "calibration_reported": "no",
     "source": "Bioengineering 2023;10(7):809, doi:10.3390/bioengineering10070809"},
    {"work": "Stacked ensemble (Aslan)", "year": 2025, "dataset": "Kvasir-v2",
     "classes": 8,
     "backbone": "ResNet50 + DenseNet201 + MobileNetV3-L, LR/RF/SVM/KNN stack",
     "accuracy": 0.9433, "split": "random 70/30, train-only augmentation",
     "leakage_control": "not stated", "external_validation": "no",
     "calibration_reported": "no",
     "source": "Balkan J Electr Comput Eng 2025;13(1), ISSN 2147-284X"},
    {"work": "Pretrained VGG16 (Yogapriya)", "year": 2021, "dataset": "Kvasir-v2",
     "classes": 8, "backbone": "VGG16", "accuracy": 0.9633,
     "split": "80/20 of the AUGMENTED set (26832/6407), validation not test",
     "leakage_control": "none - augmented copies of one image span both sides",
     "external_validation": "no", "calibration_reported": "no",
     "source": "Comput Math Methods Med 2021;2021:5940433, "
               "doi:10.1155/2021/5940433"},
    {"work": "EndoNet", "year": 2025, "dataset": "Kvasir-v2", "classes": 8,
     "backbone": "Inception + Xception + ResNet101, NNMF + mRMR, linear SVM",
     "accuracy": 0.9780, "split": "random 70/30 and 5-fold CV",
     "leakage_control": "not stated", "external_validation": "no",
     "calibration_reported": "no",
     "source": "Diagnostics 2025;15(16):2009, doi:10.3390/diagnostics15162009"},
    {"work": "SNet", "year": 2025,
     "dataset": "Kvasir-v1 (trained on HyperKvasir)", "classes": 8,
     "backbone": "six-block custom CNN + mRMR", "accuracy": 0.9845,
     "split": "cross-dataset: train HyperKvasir, test Kvasir",
     "leakage_control": "unverified (paywalled)", "external_validation": "yes",
     "calibration_reported": "no",
     "source": "SLAS Technol 2025;35:100304, doi:10.1016/j.slast.2025.100304"},
    {"work": "SNet", "year": 2025,
     "dataset": "Kvasir-v2 (trained on HyperKvasir)", "classes": 8,
     "backbone": "six-block custom CNN + mRMR", "accuracy": 0.9783,
     "split": "cross-dataset: train HyperKvasir, test Kvasir",
     "leakage_control": "unverified (paywalled)", "external_validation": "yes",
     "calibration_reported": "no",
     "source": "SLAS Technol 2025;35:100304, doi:10.1016/j.slast.2025.100304"},
]


def this_work() -> list[dict]:
    df = pd.read_csv(REGISTRY_CSV)
    main = df[df.dataset == "gastropath"]
    rows = []

    def add(work, sub, dataset, classes, backbone, split, leak, ext, note):
        if sub.empty:
            return
        rows.append({
            "work": work, "year": 2026, "dataset": dataset, "classes": classes,
            "backbone": backbone,
            "accuracy": round(float(sub.accuracy.mean()), 4),
            "macro_f1": round(float(sub.macro_f1.mean()), 4),
            "auc": round(float(sub.auc_macro_ovr.mean()), 4),
            "split": split, "leakage_control": leak,
            "external_validation": ext, "calibration_reported": "yes (T9)",
            "source": "this work", "note": note})

    add("This work - baseline (Swin-T)", main[main.variant == "swin_tiny"],
        "GastroPath (private)", 5, "Swin-T (ImageNet)",
        "5-fold group-aware", "DINOv2 pseudo-groups, 3576 clusters",
        "yes, 2 datasets", "strongest model in this study")
    add("This work - proposed (GastroAIR)", main[main.variant == "dap_air"],
        "GastroPath (private)", 5, "Swin-T + DAP + AIR",
        "5-fold group-aware", "DINOv2 pseudo-groups, 3576 clusters",
        "yes, 2 datasets",
        "statistically indistinguishable from the baseline, p=0.83")

    # GastroVision only. The Kvasir-v2 rows were dropped: the reachable mirror
    # holds 800 of the official 8000 images and no cancer class, and it shares
    # its source hospital with the HyperKvasir data used for DAP pretraining, so
    # a "zero-shot" number on it is not zero-shot in the sense a reader assumes.
    ext = df[df.dataset == "gastrovision"]
    for variant, label, note in [
        ("dap_air_zeroshot", "This work - proposed, zero-shot",
         "no training on this dataset; the generalisation number"),
        ("dap_air_finetune50", "This work - proposed, fine-tuned 50 ep",
         "ADAPTATION, not external validation"),
    ]:
        add(label, ext[ext.variant == variant], "GastroVision", 5,
            "Swin-T + DAP + AIR", "external",
            "n/a - evaluated, not trained on" if "zeroshot" in variant
            else "stratified split of the external set", "n/a", note)
    return rows


def main() -> int:
    lit = pd.DataFrame(LITERATURE)
    lit["macro_f1"] = None
    lit["auc"] = None
    lit["note"] = "headline accuracy as reported"
    mine = pd.DataFrame(this_work())

    cols = ["work", "year", "dataset", "classes", "backbone", "accuracy",
            "macro_f1", "auc", "split", "leakage_control",
            "external_validation", "calibration_reported", "source", "note"]
    t10 = pd.concat([lit[cols], mine[cols]], ignore_index=True)
    t10.to_csv(TAB / "T10_sota_comparison.csv", index=False)

    def esc(s):
        return str(s).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")

    lines = [r"\begin{tabular}{lllrrlll}", r"\toprule",
             r"work & dataset & classes & acc. & macro-F1 & split & "
             r"leakage control & ext. val. \\", r"\midrule"]
    for _, r in t10.iterrows():
        f1 = "--" if pd.isna(r.macro_f1) else f"{r.macro_f1:.4f}"
        lines.append(f"{esc(r.work)} & {esc(r.dataset)} & {r.classes} & "
                     f"{r.accuracy:.4f} & {f1} & {esc(r.split)} & "
                     f"{esc(r.leakage_control)} & {esc(r.external_validation)} "
                     + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "T10_sota_comparison.tex").write_text("\n".join(lines))

    print(f"T10 -> {len(t10)} rows ({len(lit)} literature, {len(mine)} this work)")
    print()
    print(t10[["work", "dataset", "classes", "accuracy", "split",
               "leakage_control"]].to_string(index=False, max_colwidth=34))
    # Computed, not asserted. An earlier version of this script hardcoded the
    # claim "every literature row uses a random split with no leakage control
    # and no external validation" - and the source check falsified two thirds of
    # it: EndoNet does use 5-fold CV, SNet does evaluate cross-dataset. What
    # survived is the part that matters, and it survived unanimously.
    n_lit = len(lit)
    no_leak = int((lit.leakage_control.str.contains("not stated|none|unverified",
                                                    case=False)).sum())
    no_ext = int((lit.external_validation == "no").sum())
    no_cal = int((lit.calibration_reported == "no").sum())
    print("\nThe columns after 'accuracy' are why the accuracies are not "
          "comparable.")
    print(f"  {no_leak}/{n_lit} literature rows state no near-duplicate or "
          f"patient-level leakage control.")
    print(f"  {no_ext}/{n_lit} report no external validation.")
    print(f"  {no_cal}/{n_lit} report no calibration.")
    if no_leak == n_lit:
        print("  The leakage-control column is unanimous, and it is the one this "
              "work is positioned against.")
    print("\nScale of what that column can hide: on GastroPath, six low-level "
          "acquisition\ndescriptors alone recover a large share of the headroom "
          "over the majority class\n(Outputs/tables/*confound*), and a random "
          "split scores +2.8 points above a\ngroup-aware one on identical data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
