"""
Stage S1a - build the single source of truth for every downstream stage.

For every image this records geometry, quality metrics and perceptual hashes,
then clusters near-duplicates at two different Hamming thresholds:

  dup_group     tight threshold - genuine duplicates, candidates for removal
  pseudo_group  loose threshold - frames that plausibly come from the same
                video / lesion / patient.  The dataset carries no patient IDs,
                so these clusters are the only defence against train/test
                leakage: a cluster must never straddle a fold boundary.

Nothing is deleted and no image is modified.  The output is a manifest CSV that
S1b (cleaning) and S2 (splitting) both read.

    python build_manifest.py --root "GastroPath Dataset" --out Data/interim
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Thresholds swept so the chosen value can be justified in the paper rather
# than asserted.  Hamming distance on 64-bit pHash and dHash.
SWEEP = (0, 2, 4, 6, 8, 10, 12, 14, 16, 20)


def load_hash_module(codes_dir: Path):
    """Reuse the audited hashing/union-find code from duplicate_data.py."""
    spec = importlib.util.spec_from_file_location(
        "duplicate_data", codes_dir / "duplicate_data.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load duplicate_data.py from {codes_dir}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["duplicate_data"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# per-image quality metrics
# --------------------------------------------------------------------------

def quality_metrics(rgb: np.ndarray) -> dict:
    """
    Metrics computed inside the illuminated field of view only.

    The frames are letterboxed (black padding around a circular/rounded scope
    view), so statistics over the whole canvas would be dominated by padding
    and would not compare fairly across images.
    """
    grey = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    fov = grey > 10.0                       # illuminated pixels
    fov_frac = float(fov.mean())
    if fov.sum() < 64:                      # degenerate / near-black frame
        return {"blur_lap_var": 0.0, "brightness": 0.0, "contrast": 0.0,
                "saturation": 0.0, "specular_frac": 1.0, "fov_frac": fov_frac}

    # Laplacian variance restricted to the FOV interior.
    lap = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
           - 4.0 * grey[1:-1, 1:-1])
    inner = fov[1:-1, 1:-1]
    blur = float(lap[inner].var()) if inner.sum() > 64 else 0.0

    lit = grey[fov]
    mx = rgb.max(axis=2).astype(np.float64)
    mn = rgb.min(axis=2).astype(np.float64)
    sat = np.divide(mx - mn, np.maximum(mx, 1e-6))

    return {
        "blur_lap_var": blur,
        "brightness": float(lit.mean()),
        "contrast": float(lit.std()),
        "saturation": float(sat[fov].mean()),
        # Blown-out specular highlights - endoscopy reflections.
        "specular_frac": float((lit > 245).mean()),
        "fov_frac": fov_frac,
    }


def scan(root: Path, dd) -> list[dict]:
    files = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    print(f"{len(files)} images under {root}")

    records = []
    for i, path in enumerate(files, 1):
        try:
            with Image.open(path) as im:
                im.load()
                rgb_img = im.convert("RGB")
                arr = np.asarray(rgb_img, dtype=np.uint8)
        except Exception as exc:                                   # noqa: BLE001
            print(f"  [skip] unreadable: {path} ({exc})", file=sys.stderr)
            continue

        res = dd.image_hashes(path)
        if res is None:
            continue
        pixel_sha1, phash, dhash, width, height = res

        rel = path.relative_to(root)
        rec = {
            "relpath": str(rel),
            "cls": rel.parts[0] if len(rel.parts) > 1 else "_root",
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
            "pixel_sha1": pixel_sha1,
            "phash": int(phash),
            "dhash": int(dhash),
        }
        rec.update(quality_metrics(arr))
        records.append(rec)

        if i % 500 == 0 or i == len(files):
            print(f"  hashed {i}/{len(files)}")
    return records


# --------------------------------------------------------------------------
# clustering
# --------------------------------------------------------------------------

def cluster(records: list[dict], threshold: int, dd) -> np.ndarray:
    """
    Connected components over 'perceptually close' edges.

    Both pHash and dHash must agree the pair is close.  Requiring both is
    deliberately conservative: pHash alone merges images that merely share a
    global colour profile, which would over-cluster an endoscopy set where every
    frame is pink.
    """
    n = len(records)
    uf = dd.UnionFind(n)

    by_pixel = defaultdict(list)
    for i, rec in enumerate(records):
        by_pixel[rec["pixel_sha1"]].append(i)
    for bucket in by_pixel.values():
        for j in bucket[1:]:
            uf.union(bucket[0], j)

    ph = np.array([r["phash"] for r in records], dtype=np.uint64)
    dh = np.array([r["dhash"] for r in records], dtype=np.uint64)

    block = 1024
    for start in range(0, n, block):
        stop = min(start + block, n)
        match = ((dd.hamming(ph[start:stop, None], ph[None, :]) <= threshold) &
                 (dd.hamming(dh[start:stop, None], dh[None, :]) <= threshold))
        rows, cols = np.nonzero(match)
        for r, c in zip(rows + start, cols):
            if r < c:
                uf.union(int(r), int(c))

    roots = np.array([uf.find(i) for i in range(n)])
    # Relabel to dense 0..k-1 in first-appearance order for readable IDs.
    remap, out = {}, np.empty(n, dtype=np.int64)
    for i, r in enumerate(roots):
        if r not in remap:
            remap[r] = len(remap)
        out[i] = remap[r]
    return out


def cluster_stats(groups: np.ndarray, records: list[dict]) -> dict:
    sizes = Counter(Counter(groups.tolist()).values())
    n_groups = len(set(groups.tolist()))
    counts = Counter(groups.tolist())
    multi = [g for g, c in counts.items() if c > 1]
    in_multi = sum(counts[g] for g in multi)

    # A cluster spanning two labels means the same frame carries two diagnoses.
    cross = 0
    by_group = defaultdict(set)
    for rec, g in zip(records, groups):
        by_group[g].add(rec["cls"])
    cross = sum(1 for g, cls in by_group.items() if len(cls) > 1)

    return {
        "n_images": len(records),
        "n_groups": n_groups,
        "n_multi_image_groups": len(multi),
        "images_in_multi_groups": in_multi,
        "pct_images_in_multi_groups": round(100.0 * in_multi / len(records), 2),
        "largest_group": max(counts.values()),
        "cross_class_groups": cross,
        "size_histogram": dict(sorted(sizes.items())),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--codes", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="directory holding duplicate_data.py")
    ap.add_argument("--dup-threshold", type=int, default=2,
                    help="tight Hamming threshold - genuine duplicates")
    ap.add_argument("--group-threshold", type=int, default=None,
                    help="loose Hamming threshold for leakage pseudo-groups. "
                         "Omit to sweep and report only, choosing nothing.")
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    dd = load_hash_module(args.codes.resolve())
    records = scan(root, dd)
    if not records:
        print("no images found", file=sys.stderr)
        return 1

    # ---- threshold sweep: the evidence for whatever we pick -----------------
    print(f"\nsweeping perceptual thresholds over {len(records)} images ...")
    sweep = {}
    for t in SWEEP:
        st = cluster_stats(cluster(records, t, dd), records)
        sweep[t] = st
        print(f"  t={t:>2}  groups={st['n_groups']:>5}  "
              f"multi={st['n_multi_image_groups']:>4}  "
              f"in-multi={st['pct_images_in_multi_groups']:>5.1f}%  "
              f"largest={st['largest_group']:>4}  "
              f"cross-class={st['cross_class_groups']:>3}")

    dup_groups = cluster(records, args.dup_threshold, dd)
    for rec, g in zip(records, dup_groups):
        rec["dup_group"] = int(g)

    if args.group_threshold is not None:
        pg = cluster(records, args.group_threshold, dd)
        for rec, g in zip(records, pg):
            rec["pseudo_group"] = int(g)
    else:
        for rec in records:
            rec["pseudo_group"] = -1        # not decided yet

    # ---- quality distributions --------------------------------------------
    blur = np.array([r["blur_lap_var"] for r in records])
    per_class_blur = defaultdict(list)
    for r in records:
        per_class_blur[r["cls"]].append(r["blur_lap_var"])

    print("\nblur (Laplacian variance inside FOV):")
    print(f"  all      min={blur.min():>7.1f}  p1={np.percentile(blur,1):>7.1f}  "
          f"p5={np.percentile(blur,5):>7.1f}  med={np.median(blur):>7.1f}  "
          f"max={blur.max():>7.1f}")
    for c in sorted(per_class_blur):
        v = np.array(per_class_blur[c])
        print(f"  {c:<14} min={v.min():>7.1f}  p1={np.percentile(v,1):>7.1f}  "
              f"p5={np.percentile(v,5):>7.1f}  med={np.median(v):>7.1f}  "
              f"max={v.max():>7.1f}")

    # ---- write -------------------------------------------------------------
    import csv as _csv
    cols = ["relpath", "cls", "width", "height", "bytes", "blur_lap_var",
            "brightness", "contrast", "saturation", "specular_frac", "fov_frac",
            "phash", "dhash", "pixel_sha1", "dup_group", "pseudo_group"]
    man = args.out / "manifest.csv"
    with open(man, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)

    summary = {
        "root": str(root),
        "n_images": len(records),
        "per_class": dict(Counter(r["cls"] for r in records)),
        "dup_threshold": args.dup_threshold,
        "group_threshold": args.group_threshold,
        "threshold_sweep": {str(k): v for k, v in sweep.items()},
        "blur_percentiles": {p: float(np.percentile(blur, p))
                             for p in (0.5, 1, 2, 5, 10, 25, 50, 75, 95)},
    }
    with open(args.out / "manifest_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nwrote {man}")
    print(f"wrote {args.out / 'manifest_summary.json'}")
    if args.group_threshold is None:
        print("\npseudo_group left at -1. Re-run with --group-threshold once the "
              "sweep above has been inspected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
