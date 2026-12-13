"""
Stage S1d - how much of the class signal is acquisition rather than pathology?

A Random Forest is trained on six low-level quality descriptors only - no
texture, no shape, no colour histogram, nothing that could encode a lesion:

    FOV-restricted Laplacian variance, brightness, contrast,
    saturation, specular fraction, FOV fill

Whatever accuracy this reaches is accuracy obtainable without looking at
pathology at all.  It is the floor a real classifier must be shown to beat for
the right reasons, and the number CLAHE + colour normalisation should reduce.

Every configuration is scored twice:

    plain    StratifiedKFold          - ignores pseudo-groups
    grouped  StratifiedGroupKFold     - near-duplicate clusters kept intact

The gap between them is leakage, quantified.  Only the grouped number is
honest; the plain number is reported alongside to show what leakage buys.

    python confound_probe.py --manifest Data/interim/manifest.csv \
        --roots "GastroPath Dataset=raw" "Data/processed/clahe=clahe" \
        --out Outputs/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score

Image.MAX_IMAGE_PIXELS = None

FEATURES = ["blur_lap_var", "brightness", "contrast", "saturation",
            "specular_frac", "fov_frac"]


def quality_metrics(rgb: np.ndarray) -> dict:
    """Identical definition to build_manifest.py so numbers stay comparable."""
    grey = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    fov = grey > 10.0
    fov_frac = float(fov.mean())
    if fov.sum() < 64:
        return {"blur_lap_var": 0.0, "brightness": 0.0, "contrast": 0.0,
                "saturation": 0.0, "specular_frac": 1.0, "fov_frac": fov_frac}

    lap = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
           - 4.0 * grey[1:-1, 1:-1])
    inner = fov[1:-1, 1:-1]
    blur = float(lap[inner].var()) if inner.sum() > 64 else 0.0

    lit = grey[fov]
    mx = rgb.max(axis=2).astype(np.float64)
    mn = rgb.min(axis=2).astype(np.float64)
    sat = np.divide(mx - mn, np.maximum(mx, 1e-6))
    return {"blur_lap_var": blur, "brightness": float(lit.mean()),
            "contrast": float(lit.std()), "saturation": float(sat[fov].mean()),
            "specular_frac": float((lit > 245).mean()), "fov_frac": fov_frac}


def features_for(root: Path, relpaths: list[str]) -> pd.DataFrame:
    rows = []
    for i, rel in enumerate(relpaths, 1):
        with Image.open(root / rel) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        rows.append(quality_metrics(arr))
        if i % 1000 == 0 or i == len(relpaths):
            print(f"    {i}/{len(relpaths)}")
    return pd.DataFrame(rows)


def score(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0) -> dict:
    rf = RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1)
    plain = cross_val_score(rf, X, y, cv=StratifiedKFold(5, shuffle=True,
                                                         random_state=seed),
                            scoring="accuracy")
    grouped = cross_val_score(rf, X, y,
                              cv=StratifiedGroupKFold(5, shuffle=True,
                                                      random_state=seed),
                              groups=groups, scoring="accuracy")
    return {
        "plain_mean": float(plain.mean()), "plain_std": float(plain.std()),
        "grouped_mean": float(grouped.mean()), "grouped_std": float(grouped.std()),
        "leakage_gap": float(plain.mean() - grouped.mean()),
        "plain_folds": [round(float(v), 4) for v in plain],
        "grouped_folds": [round(float(v), 4) for v in grouped],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--roots", nargs="+", required=True,
                    help='"path=label" pairs, e.g. "GastroPath Dataset=raw"')
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    if "pseudo_group" not in df.columns or (df["pseudo_group"] < 0).all():
        print("error: manifest has no pseudo_group; run build_pseudo_groups.py "
              "with --threshold first")
        return 1

    relpaths = df["relpath"].tolist()
    y = pd.factorize(df["cls"])[0]
    groups = df["pseudo_group"].to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)

    n_cls = len(set(y.tolist()))
    majority = float(pd.Series(y).value_counts(normalize=True).max())
    results = {"chance": round(1.0 / n_cls, 4), "majority_baseline": round(majority, 4)}

    for spec in args.roots:
        path_str, _, label = spec.rpartition("=")
        root = Path(path_str).resolve()
        if not root.is_dir():
            print(f"  [skip] {label}: {root} not found")
            continue
        print(f"\n{label}: extracting features from {root}")
        X = features_for(root, relpaths)[FEATURES].to_numpy()
        results[label] = score(X, y, groups)
        r = results[label]
        print(f"  plain   5-fold acc  {r['plain_mean']:.4f} +/- {r['plain_std']:.4f}")
        print(f"  grouped 5-fold acc  {r['grouped_mean']:.4f} +/- {r['grouped_std']:.4f}"
              f"   <-- honest")
        print(f"  leakage gap         {r['leakage_gap']:+.4f}")

    out_json = args.out / "confound_probe.json"
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n{'config':<12}{'plain':>10}{'grouped':>10}{'leak gap':>10}")
    print("-" * 42)
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"{k:<12}{v['plain_mean']:>10.4f}{v['grouped_mean']:>10.4f}"
                  f"{v['leakage_gap']:>+10.4f}")
    print("-" * 42)
    print(f"{'chance':<12}{results['chance']:>10.4f}")
    print(f"{'majority':<12}{results['majority_baseline']:>10.4f}")
    print(f"\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
