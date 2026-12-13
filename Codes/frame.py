from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def fov_bbox(rgb: np.ndarray, thresh: int = 1) -> tuple[int, int, int, int]:
    """Bounding box of the non-black region, as (left, top, right, bottom)."""
    lit = rgb.max(axis=2) > thresh
    rows = np.flatnonzero(lit.any(axis=1))
    cols = np.flatnonzero(lit.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return 0, 0, rgb.shape[1], rgb.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def normalise(src: Path, dst: Path, size: int, quality: int) -> tuple[int, int, float]:
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
        in_w, in_h = rgb.size

        left, top, right, bottom = fov_bbox(arr)
        cropped = rgb.crop((left, top, right, bottom))

        # Pad to square, centred, so nothing is stretched.
        cw, ch = cropped.size
        side = max(cw, ch)
        square = Image.new("RGB", (side, side), (0, 0, 0))
        square.paste(cropped, ((side - cw) // 2, (side - ch) // 2))

        out = square.resize((size, size), Image.Resampling.LANCZOS)

    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, quality=quality, subsampling=0)

    fill = float((np.asarray(out.convert("L")) > 0).mean())
    return in_w, in_h, fill


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="source dataset root")
    ap.add_argument("--dst", required=True, type=Path, help="destination root")
    ap.add_argument("--size", type=int, default=512, help="output edge in pixels")
    ap.add_argument("--quality", type=int, default=95, help="output JPEG quality")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the input geometry and exit without writing")
    args = ap.parse_args()

    src = args.src.resolve()
    if not src.is_dir():
        print(f"error: {src} is not a directory", file=sys.stderr)
        return 1

    files = sorted(p for p in src.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not files:
        print(f"no images under {src}", file=sys.stderr)
        return 1
    print(f"{len(files)} images under {src}")

    if args.dry_run:
        sizes = Counter()
        for p in files:
            with Image.open(p) as im:
                sizes[im.size] += 1
        print("\ninput geometry:")
        for (w, h), n in sizes.most_common():
            print(f"  {w}x{h}  n={n:>5}  aspect {w/h:.3f}")
        print(f"\nwould write {len(files)} images at "
              f"{args.size}x{args.size} to {args.dst}")
        return 0

    in_sizes, fills, done = Counter(), [], 0
    for i, p in enumerate(files, 1):
        try:
            w, h, fill = normalise(p, args.dst / p.relative_to(src), args.size,
                                   args.quality)
        except Exception as exc:                                   # noqa: BLE001
            print(f"  [skip] {p}: {exc}", file=sys.stderr)
            continue
        in_sizes[(w, h)] += 1
        fills.append(fill)
        done += 1
        if i % 500 == 0 or i == len(files):
            print(f"  framed {i}/{len(files)}")

    print("\ninput geometry consumed:")
    for (w, h), n in in_sizes.most_common():
        print(f"  {w}x{h}  n={n:>5}  aspect {w/h:.3f}")

    f = np.array(fills)
    print(f"\noutput: {done} images at {args.size}x{args.size}")
    print(f"field of view fills: mean {f.mean():.1%}  "
          f"min {f.min():.1%}  max {f.max():.1%}  sd {f.std():.2%}")
    print("\nRe-run duplicate_data.py - resizing can create new near-duplicates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
