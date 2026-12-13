"""
Stage S1c - contrast enhancement and colour normalisation.

Two details that matter here and are easy to get wrong:

1. The frames are letterboxed - a rounded scope view on black padding, filling
   only ~85 % of the canvas.  Running CLAHE over the whole canvas lets the black
   border into every tile histogram, which crushes real mucosal contrast and
   amplifies noise along the border.  So the FOV is masked and CLAHE is applied
   to the illuminated region only; padding is written back as exact black.

2. Colour normalisation is gray-world white balance computed **inside the FOV**,
   for the same reason.  Specular highlights are excluded from the gain estimate
   so a single bright reflection cannot drag the whole frame dark.

This step is deterministic, so it may run before splitting without leaking.
Its value is not assumed: run confound_probe.py before and after to report how
much acquisition bias it removes, and keep a T5 row for it.

    python apply_clahe.py --src "GastroPath Dataset" --dst Data/processed/clahe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def fov_mask(bgr: np.ndarray, thresh: int = 10) -> np.ndarray:
    """
    Illuminated region of the scope view.

    A plain brightness threshold leaves pepper noise inside dark mucosa and a
    ragged edge, so the mask is closed and then reduced to its largest connected
    component - the scope aperture is one blob by construction.
    """
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = (grey > thresh).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)

    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = (lab == largest).astype(np.uint8)
    # Fill interior holes so dark lumen inside the view is not treated as padding.
    ff = m.copy()
    h, w = ff.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    return (m | (1 - ff)).astype(bool)


def gray_world(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-channel gain so the FOV mean is neutral grey. Highlights excluded."""
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    use = mask & (grey < 245)                    # drop specular reflections
    if use.sum() < 64:
        return bgr
    means = np.array([bgr[..., c][use].mean() for c in range(3)], dtype=np.float64)
    means = np.maximum(means, 1e-6)
    gains = means.mean() / means
    out = bgr.astype(np.float32) * gains.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe_in_fov(bgr: np.ndarray, mask: np.ndarray, clip: float,
                 grid: int) -> np.ndarray:
    """
    CLAHE on the L channel of LAB, restricted to the FOV.

    The masked-out region is filled with the FOV mean before equalisation so the
    tile histograms near the border see plausible tissue values instead of a
    black cliff; the result is then re-masked.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    filled = L.copy()
    filled[~mask] = int(L[mask].mean()) if mask.any() else 0

    eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(filled)
    L_out = L.copy()
    L_out[mask] = eq[mask]
    lab[..., 0] = L_out

    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out[~mask] = 0                               # padding stays exact black
    return out


def process(src: Path, dst: Path, clip: float, grid: int,
            quality: int, white_balance: bool) -> float:
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("unreadable")
    mask = fov_mask(bgr)
    if white_balance:
        bgr = gray_world(bgr, mask)
    out = clahe_in_fov(bgr, mask, clip, grid)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return float(mask.mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--clip", type=float, default=2.0, help="CLAHE clip limit")
    ap.add_argument("--grid", type=int, default=8, help="CLAHE tile grid size")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--no-white-balance", action="store_true")
    args = ap.parse_args()

    src = args.src.resolve()
    files = sorted(p for p in src.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"no images under {src}", file=sys.stderr)
        return 1
    print(f"{len(files)} images  clip={args.clip} grid={args.grid} "
          f"white_balance={not args.no_white_balance}")

    fills, done, failed = [], 0, []
    for i, p in enumerate(files, 1):
        try:
            fills.append(process(p, args.dst / p.relative_to(src), args.clip,
                                 args.grid, args.quality,
                                 not args.no_white_balance))
            done += 1
        except Exception as exc:                                   # noqa: BLE001
            print(f"  [skip] {p}: {exc}", file=sys.stderr)
            failed.append(str(p.relative_to(src)))
        if i % 500 == 0 or i == len(files):
            print(f"  processed {i}/{len(files)}")

    f = np.array(fills)
    print(f"\nwrote {done} images to {args.dst}")
    print(f"FOV mask fill: mean {f.mean():.1%}  min {f.min():.1%}  max {f.max():.1%}")
    if failed:
        print(f"{len(failed)} failures")

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    with open(args.dst.parent / f"{args.dst.name}_clahe_params.json", "w") as fh:
        json.dump({"src": str(src), "dst": str(args.dst), "clip": args.clip,
                   "grid": args.grid, "jpeg_quality": args.quality,
                   "white_balance": not args.no_white_balance,
                   "n_written": done, "failed": failed,
                   "fov_fill_mean": float(f.mean())}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
