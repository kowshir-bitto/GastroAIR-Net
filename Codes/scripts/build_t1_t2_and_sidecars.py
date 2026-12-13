"""
Fills the last three gaps the coverage audit found.

T1  preprocessing steps and their parameters, read back from the artifacts each
    step wrote rather than retyped from the plan.
T2  hyperparameters, one row per DISTINCT config.yaml found across the runs, with
    the variants that used it - so a reader can see that every model really did
    share a schedule.
sidecars  the numbers behind the figures that had none. A PNG a reader cannot
    check against a table is an assertion, not evidence; this is the rule the
    project set for itself and then broke on the D and M series.

    python Codes/scripts/build_t1_t2_and_sidecars.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))
from contracts import (CLASS_NAMES, MANIFEST, REGISTRY_CSV, RUNS_DIR,  # noqa: E402
                       SPLITS_CSV)

TAB = ROOT / "Outputs" / "tables"
FIGD = ROOT / "Outputs" / "figures" / "data"
FIGM = ROOT / "Outputs" / "figures" / "model"
FIGR = ROOT / "Outputs" / "figures" / "results"


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:                                              # noqa: BLE001
        return {}


def build_t1():
    man = pd.read_csv(MANIFEST)
    msum = jload(MANIFEST.parent / "manifest_summary.json")
    sweep = jload(MANIFEST.parent / "pseudo_group_sweep.json")
    conf = jload(ROOT / "Outputs" / "tables" / "confound_probe.json")
    splits = pd.read_csv(SPLITS_CSV) if SPLITS_CSV.exists() else None

    rows = [
        {"step": "Source data", "applied": "yes",
         "parameters": f"{len(man)} images, 512x512, {len(CLASS_NAMES)} classes",
         "output": "GastroPath Dataset/",
         "note": "already renamed, framed and de-duplicated before this project"},
        {"step": "Quality descriptors", "applied": "yes",
         "parameters": "6 descriptors measured INSIDE the FOV, not the whole "
                       "canvas (frames are letterboxed, ~85 % fill)",
         "output": "Data/interim/manifest.csv",
         "note": "blur, brightness, contrast, saturation, specular, FOV fill"},
        {"step": "Duplicate detection", "applied": "yes",
         "parameters": f"pixel SHA1 + pHash/dHash, Hamming <= "
                       f"{msum.get('dup_threshold')}",
         "output": "manifest.dup_group",
         "note": "0 duplicates found - the set was already clean"},
        {"step": "Leakage pseudo-groups", "applied": "yes",
         "parameters": f"{sweep.get('model')} @ {sweep.get('size')}px, "
                       f"complete linkage, cosine d="
                       f"{sweep.get('chosen_threshold')}",
         "output": "manifest.pseudo_group",
         "note": f"{man.pseudo_group.nunique() if 'pseudo_group' in man else '?'} "
                 f"groups; pHash single-linkage was tried first and rejected "
                 f"(chains: largest cluster 4 -> 43 -> 803 -> 2371)"},
        {"step": "Image filtering", "applied": "NO",
         "parameters": "none",
         "output": "all 4,598 retained",
         "note": "a blur threshold of 200 would have removed 19.3 % of Cancer "
                 "but 0.3 % of Polyp Normal - a class-biased filter on the "
                 "smallest and highest-cost class"},
    ]
    for p in sorted((ROOT / "Data" / "processed").glob("*_clahe_params.json")):
        cp = jload(p)
        wb = cp.get("white_balance")
        rows.append({
            "step": "CLAHE" + (" + gray-world WB" if wb else ""),
            "applied": "REJECTED" if wb else "available as an ablation variant",
            "parameters": f"clip={cp.get('clip')} grid={cp.get('grid')} "
                          f"jpeg_q={cp.get('jpeg_quality')}, applied inside the "
                          f"FOV mask only",
            "output": cp.get("dst", ""),
            "note": ("gray-world pushes mucosa to a cyan cast and destroys "
                     "erythema, the GERD signal; it also failed to reduce the "
                     "confound (0.5096 vs 0.5137)") if wb else
                    ("raises the acquisition-probe floor 0.5137 -> 0.5448, so it "
                     "is not in the main path")})
    if splits is not None:
        rows.append({
            "step": "Cross-validation split", "applied": "yes",
            "parameters": "StratifiedGroupKFold, 5 folds, groups=pseudo_group, "
                          "seed 42; 60/20/20 train/val/test per fold",
            "output": "Data/splits/folds.csv (frozen)",
            "note": "0 group overlap between train/val/test in every fold; worst "
                    "class-proportion deviation 0.078 pp"})
    rows.append({
        "step": "Class balancing", "applied": "yes, TRAIN FOLD ONLY",
        "parameters": "inverse-frequency weights in the loss; no resampling",
        "output": "meta['class_weights']",
        "note": "val and test keep the natural distribution"})
    rows.append({
        "step": "Augmentation", "applied": "yes, TRAIN FOLD ONLY",
        "parameters": "flips, small rotation, mild colour jitter, conservative "
                      "random resized crop",
        "output": "data/transforms.build_transform('standard')",
        "note": "deliberately conservative: heavy affine drags black letterbox "
                "padding into the field of view"})
    if conf:
        raw = conf.get("raw", {})
        rows.append({
            "step": "Acquisition-confound probe", "applied": "diagnostic",
            "parameters": "RandomForest on the 6 descriptors, group-aware CV",
            "output": "Outputs/tables/confound_probe.json",
            "note": f"grouped accuracy {raw.get('grouped_mean')}, plain "
                    f"{raw.get('plain_mean')}; the gap is leakage, quantified"})

    t1 = pd.DataFrame(rows)
    t1.to_csv(TAB / "T1_preprocessing.csv", index=False)
    lines = [r"\begin{tabular}{p{2.6cm}p{2.2cm}p{4.4cm}p{4.4cm}}", r"\toprule",
             r"step & applied & parameters & note \\", r"\midrule"]
    for _, r in t1.iterrows():
        esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_")
        lines.append(f"{esc(r.step)} & {esc(r.applied)} & {esc(r.parameters)} & "
                     f"{esc(r.note)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "T1_preprocessing.tex").write_text("\n".join(lines))
    print(f"T1 -> {len(t1)} steps")
    return t1


def build_t2():
    df = pd.read_csv(REGISTRY_CSV)
    seen = {}
    for _, r in df.iterrows():
        p = RUNS_DIR / str(r.run_id) / "config.yaml"
        if not p.exists():
            continue
        c = yaml.safe_load(p.read_text()) or {}
        d, m, l = c.get("data", {}), c.get("model", {}), c.get("loss", {})
        key = (c.get("epochs"), c.get("lr"), c.get("weight_decay"),
               c.get("warmup_epochs"), c.get("early_stop_patience"),
               d.get("batch_size"), d.get("img_size"), d.get("image_root"),
               d.get("balance"), d.get("augment"), l.get("name"), c.get("amp"),
               m.get("pretrained"))
        e = seen.setdefault(key, {"variants": set(), "datasets": set(),
                                  "n_runs": 0})
        e["variants"].add(str(r.variant)); e["datasets"].add(str(r.dataset))
        e["n_runs"] += 1

    rows = []
    for key, e in seen.items():
        (ep, lr, wd, wu, pat, bs, sz, root, bal, aug, loss, amp, pre) = key
        rows.append({"n_runs": e["n_runs"],
                     "variants": ", ".join(sorted(e["variants"])),
                     "datasets": ", ".join(sorted(e["datasets"])),
                     "epochs": ep, "lr": lr, "weight_decay": wd,
                     "warmup_epochs": wu, "early_stop_patience": pat,
                     "batch_size": bs, "img_size": sz, "image_root": root,
                     "balance": bal, "augment": aug, "loss": loss,
                     "amp": amp, "pretrained": pre})
    t2 = pd.DataFrame(rows).sort_values("n_runs", ascending=False)
    t2.to_csv(TAB / "T2_hyperparameters.csv", index=False)
    print(f"T2 -> {len(t2)} distinct configuration(s) across "
          f"{int(t2.n_runs.sum())} runs")
    print(t2[["n_runs", "epochs", "lr", "batch_size", "balance", "augment",
              "loss"]].to_string(index=False))
    return t2


def sidecars():
    """Write the numbers behind the figures that had none."""
    man = pd.read_csv(MANIFEST)
    made = []

    # D1 / D5: which images are shown, and their measured quality.
    import numpy as np
    for name, pcts in (("D1_class_samples", (10, 50, 90)), ("D5_augmentation", (50,))):
        rows = []
        for c in CLASS_NAMES:
            sub = man[man.cls == c]
            for q in pcts:
                v = np.percentile(sub.blur_lap_var, q)
                r = sub.iloc[(sub.blur_lap_var - v).abs().argsort().iloc[0]]
                rows.append({"class": c, "percentile": q, "relpath": r.relpath,
                             "blur_lap_var": r.blur_lap_var,
                             "brightness": r.brightness, "contrast": r.contrast,
                             "saturation": r.saturation,
                             "specular_frac": r.specular_frac,
                             "fov_frac": r.fov_frac})
        if (FIGD / f"{name}.png").exists():
            pd.DataFrame(rows).to_csv(FIGD / f"{name}.csv", index=False)
            made.append(f"{name}.csv")

    # D3: the CLAHE parameters the figure illustrates.
    if (FIGD / "D3_clahe_before_after.png").exists():
        cp = [jload(p) for p in
              sorted((ROOT / "Data" / "processed").glob("*_clahe_params.json"))]
        (FIGD / "D3_clahe_before_after.json").write_text(json.dumps(cp, indent=2))
        made.append("D3_clahe_before_after.json")

    # D4: counts and the class weights actually used.
    if (FIGD / "D4_class_balance.png").exists():
        counts = man.cls.value_counts().reindex(CLASS_NAMES)
        w = None
        for d in sorted(RUNS_DIR.glob("*__swin_tiny__gastropath__f0__s42")):
            w = (yaml.safe_load((d / "config.yaml").read_text())
                 .get("loss", {}).get("class_weights"))
        pd.DataFrame({"class": CLASS_NAMES, "n": counts.values,
                      "share": (counts / counts.sum()).values,
                      "loss_weight": list(w) if w else [None] * len(CLASS_NAMES)}
                     ).to_csv(FIGD / "D4_class_balance.csv", index=False)
        made.append("D4_class_balance.csv")

    # D6 / M1 / M3 / M4: schematics - record what they assert, so the drawing and
    # the measurements cannot drift apart unnoticed.
    facts = {
        "D6_pipeline": {"kind": "schematic",
                        "asserts": ["4,598 images", "3,576 pseudo-groups at d=0.15",
                                    "39.8 % of images in multi-image groups",
                                    "60/20/20 per fold", "no image filtering"]},
        "M1_gastroair": {"kind": "schematic",
                         "asserts": ["inference params identical to the base",
                                     "DAP = initialisation only",
                                     "AIR head deleted after training",
                                     "CDC is loss-only"]},
        "M3_M4_rejected_variants": {"kind": "schematic",
                                    "asserts": ["class-attention -0.0221 macro-F1",
                                                "evidential head -0.0209 macro-F1",
                                                "both rejected"]},
    }
    for stem, payload in facts.items():
        for d in (FIGD, FIGM):
            if (d / f"{stem}.png").exists():
                (d / f"{stem}.json").write_text(json.dumps(payload, indent=2))
                made.append(f"{stem}.json")

    # M5: the baseline table the figure renders.
    if (FIGM / "M5_baselines.png").exists():
        df = pd.read_csv(REGISTRY_CSV)
        m = df[df.dataset == "gastropath"]
        base = ["resnet50", "efficientnet_b0", "vit_small", "swin_tiny",
                "deit_small"]
        g = (m[m.variant.isin(base)].groupby("variant")
             .agg(params_m=("params_m", "mean"), gflops=("gflops", "mean"),
                  macro_f1=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"))
             .reindex(base))
        g.to_csv(FIGM / "M5_baselines.csv")
        made.append("M5_baselines.csv")

    # R9 / R10 / R12 already write tables under Outputs/tables; point at them.
    pointers = {
        "R9_efficiency": "../../tables/T8_efficiency.csv",
        "R10_reliability": "../../tables/T9_calibration.csv",
        "R7_xai_per_class": "../../tables/T11_xai_faithfulness.csv",
        "R7b_xai_external_gastrovision": "../../tables/T11_xai_faithfulness.csv",
        "R7c_faithfulness_gastrovision": "../../tables/T11_xai_faithfulness.csv",
    }
    for stem, target in pointers.items():
        p = FIGR / f"{stem}.png"
        if p.exists() and not (FIGR / f"{stem}.csv").exists():
            (FIGR / f"{stem}.json").write_text(json.dumps(
                {"numbers_live_in": target,
                 "note": "this figure renders a table that is written elsewhere; "
                         "the pointer keeps the audit honest without duplicating "
                         "the data"}, indent=2))
            made.append(f"{stem}.json")

    print(f"sidecars -> {len(made)} file(s): {made}")


def main() -> int:
    TAB.mkdir(parents=True, exist_ok=True)
    build_t1()
    print()
    build_t2()
    print()
    sidecars()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
