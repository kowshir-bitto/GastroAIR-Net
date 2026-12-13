from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def slugify(folder_name: str) -> str:
    """'Gerd Normal' -> 'gerd_normal';  'Polyp-Normal' -> 'polyp_normal'."""
    s = folder_name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_") or "class"


def natural_key(name: str):
    """Sort '2' before '10' instead of lexicographically."""
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", name)]


def plan_renames(root: Path, pad: int, ext_override: str | None):
    """Build the full old -> new mapping, one class folder at a time."""
    class_dirs = sorted((d for d in root.iterdir() if d.is_dir()),
                        key=lambda d: natural_key(d.name))
    if not class_dirs:
        class_dirs = [root]

    mapping, per_class = [], {}
    for cdir in class_dirs:
        prefix = slugify(cdir.name)
        files = sorted(
            (p for p in cdir.iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: natural_key(p.name),
        )
        for i, src in enumerate(files, 1):
            ext = ext_override or src.suffix.lower()
            if ext == ".jpeg":
                ext = ".jpg"
            num = str(i).zfill(pad) if pad else str(i)
            dst = cdir / f"{prefix}{num}{ext}"
            mapping.append({
                "class": cdir.name,
                "old_relpath": str(src.relative_to(root)),
                "new_relpath": str(dst.relative_to(root)),
                "unchanged": src.name == dst.name,
            })
        per_class[cdir.name] = {"prefix": prefix, "count": len(files)}
    return mapping, per_class


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path,
                    help="dataset root containing one sub-directory per class")
    ap.add_argument("--apply", action="store_true",
                    help="perform the renames (without this it is a preview)")
    ap.add_argument("--pad", type=int, default=0,
                    help="zero-pad the index to N digits (default 0 = no padding, "
                         "i.e. cancer1 ... cancer398)")
    ap.add_argument("--ext", default=None,
                    help="force this extension on every file, e.g. .jpg")
    ap.add_argument("--out", type=Path, default=Path("rename_mapping.csv"),
                    help="where to write the old -> new mapping CSV")
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 1

    mapping, per_class = plan_renames(root, args.pad, args.ext)
    if not mapping:
        print("no images found")
        return 1

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["class", "old_relpath",
                                           "new_relpath", "unchanged"])
        w.writeheader()
        w.writerows(mapping)

    print("=" * 66)
    print(f'{"Class":<16}{"Prefix":<16}{"Files":>8}   {"Example":<20}')
    print("-" * 66)
    for cls, info in per_class.items():
        example = f'{info["prefix"]}1 .. {info["prefix"]}{info["count"]}'
        print(f'{cls:<16}{info["prefix"]:<16}{info["count"]:>8}   {example:<20}')
    print("-" * 66)
    total = sum(i["count"] for i in per_class.values())
    changed = sum(1 for m in mapping if not m["unchanged"])
    print(f'{"TOTAL":<16}{"":<16}{total:>8}')
    print("=" * 66)
    print(f"{changed} of {total} files need a new name.  mapping -> {args.out}")

    if not args.apply:
        print("\nPREVIEW - nothing renamed. Re-run with --apply.")
        return 0

    # Pass 1: move every file to a collision-proof temporary name.
    # Pass 2: move the temporaries onto their final names.
    tmp_pairs = []
    for idx, m in enumerate(mapping):
        src = root / m["old_relpath"]
        if not src.exists():
            print(f"  [warn] missing, skipped: {src}", file=sys.stderr)
            continue
        tmp = src.with_name(f".__rn{idx}__{src.name}")
        src.rename(tmp)
        tmp_pairs.append((tmp, root / m["new_relpath"]))

    done = 0
    for tmp, dst in tmp_pairs:
        if dst.exists():
            print(f"  [warn] target already exists, left as {tmp.name}: {dst}",
                  file=sys.stderr)
            continue
        tmp.rename(dst)
        done += 1

    print(f"\n{done} files renamed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
