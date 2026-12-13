from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Filename fragments that mark a file as a copy rather than an original.
# Used only to decide which member of a duplicate group to keep.
COPY_MARKERS = (
    re.compile(r"\(\s*\d+\s*\)"),        # "001 (2).jpg"  - browser / file-manager copy
    re.compile(r"_bak", re.IGNORECASE),  # "001.jpg_bak.jpg"
    re.compile(r"\bcopy\b", re.IGNORECASE),
    re.compile(r"\.jpg[_.]", re.IGNORECASE),  # "007.jpg_tbyugubak.jpg" - double extension
)


# --------------------------------------------------------------------------
# hashing
# --------------------------------------------------------------------------

def md5_file(path: Path, chunk: int = 1 << 20) -> str:
    """MD5 over raw file bytes."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _dct_matrix(n: int) -> np.ndarray:
    """DCT-II basis matrix, so pHash needs no scipy."""
    k = np.arange(n).reshape(1, n)
    i = np.arange(n).reshape(n, 1)
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[:, 0] *= 1.0 / np.sqrt(2)
    return m * np.sqrt(2.0 / n)


_DCT32 = _dct_matrix(32)


def _bits_to_uint64(bits: np.ndarray) -> np.uint64:
    """Pack a 64-element boolean array into one uint64."""
    packed = np.packbits(bits.astype(np.uint8).reshape(-1))
    return np.frombuffer(packed.tobytes(), dtype=">u8")[0].astype(np.uint64)


def image_hashes(path: Path):
    """Return (pixel_sha1, phash, dhash, width, height) or None if unreadable."""
    try:
        with Image.open(path) as im:
            im.load()
            rgb = im.convert("RGB")
            width, height = rgb.size
            pixel_sha1 = hashlib.sha1(np.asarray(rgb, dtype=np.uint8).tobytes()).hexdigest()
            grey = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
                              dtype=np.float64)
    except Exception as exc:                                  # noqa: BLE001
        print(f"  [skip] unreadable: {path} ({exc})", file=sys.stderr)
        return None

    # pHash: DCT-II, keep the top-left 8x8 low-frequency block, drop the DC
    # term, threshold at the median.
    dct = _DCT32.T @ grey @ _DCT32
    low = dct[:8, :8].flatten()
    phash = _bits_to_uint64(low > np.median(low[1:]))

    # dHash: horizontal gradient on a 9x8 grid.
    small = np.asarray(
        Image.fromarray(grey.astype(np.uint8)).resize((9, 8), Image.Resampling.LANCZOS),
        dtype=np.int16,
    )
    dhash = _bits_to_uint64(small[:, 1:] > small[:, :-1])

    return pixel_sha1, phash, dhash, width, height


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance between uint64 hash arrays."""
    x = np.bitwise_xor(a, b)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x).astype(np.int16)
    # Portable fallback for numpy < 2.0.
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.int16)
    out = np.zeros(x.shape, dtype=np.int16)
    for shift in range(0, 64, 8):
        out += lut[((x >> np.uint64(shift)) & np.uint64(0xFF)).astype(np.uint8)]
    return out


# --------------------------------------------------------------------------
# union-find
# --------------------------------------------------------------------------

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


# --------------------------------------------------------------------------
# keeper selection
# --------------------------------------------------------------------------

def copy_penalty(name: str) -> int:
    """How many 'this is a copy' markers the filename carries."""
    return sum(1 for pat in COPY_MARKERS if pat.search(name))


def keeper_sort_key(rec: dict):
    """
    Deterministic ranking - the first record after sorting is kept.
    Prefer: clean filename, then highest resolution, then largest file,
    then shortest name, then lexicographic path (ties broken reproducibly).
    """
    return (
        copy_penalty(rec["name"]),
        -(rec["width"] * rec["height"]),
        -rec["bytes"],
        len(rec["name"]),
        rec["relpath"],
    )


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def scan(root: Path) -> list[dict]:
    """Collect and hash every image under root."""
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    print(f"Found {len(files)} images under {root}")

    records: list[dict] = []
    for idx, path in enumerate(files, 1):
        if idx % 500 == 0 or idx == len(files):
            print(f"  hashed {idx}/{len(files)}")
        res = image_hashes(path)
        if res is None:
            continue
        pixel_sha1, phash, dhash, width, height = res
        rel = path.relative_to(root)
        records.append({
            "path": path,
            "relpath": str(rel),
            "name": path.name,
            "cls": rel.parts[0] if len(rel.parts) > 1 else "_root",
            "md5": md5_file(path),
            "pixel_sha1": pixel_sha1,
            "phash": phash,
            "dhash": dhash,
            "width": width,
            "height": height,
            "bytes": path.stat().st_size,
        })
    return records


def build_groups(records: list[dict], threshold: int) -> tuple[UnionFind, dict]:
    """Union records that are exact, pixel-identical or near-duplicate."""
    uf = UnionFind(len(records))
    level = {}                                     # (i, j) -> level label

    by_md5 = defaultdict(list)
    by_pixel = defaultdict(list)
    for i, rec in enumerate(records):
        by_md5[rec["md5"]].append(i)
        by_pixel[rec["pixel_sha1"]].append(i)

    for bucket in by_md5.values():
        for j in bucket[1:]:
            uf.union(bucket[0], j)
            level[(bucket[0], j)] = "EXACT"

    for bucket in by_pixel.values():
        for j in bucket[1:]:
            uf.union(bucket[0], j)
            level.setdefault((bucket[0], j), "PIXEL")

    # Perceptual pass: blocked all-pairs Hamming over packed uint64 hashes.
    phashes = np.array([r["phash"] for r in records], dtype=np.uint64)
    dhashes = np.array([r["dhash"] for r in records], dtype=np.uint64)
    n = len(records)
    block = 1024
    for start in range(0, n, block):
        stop = min(start + block, n)
        dp = hamming(phashes[start:stop, None], phashes[None, :])
        dd = hamming(dhashes[start:stop, None], dhashes[None, :])
        match = (dp <= threshold) & (dd <= threshold)
        rows, cols = np.nonzero(match)
        for r, c in zip(rows + start, cols):
            if r < c:
                uf.union(int(r), int(c))
                level.setdefault((int(r), int(c)), "NEAR")
        if stop % 2048 == 0 or stop == n:
            print(f"  compared {stop}/{n}")

    return uf, level


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path,
                    help="dataset root containing one sub-directory per class")
    ap.add_argument("--threshold", type=int, default=2,
                    help="max Hamming distance for a perceptual match (default 2; "
                         "0 = perceptually identical only)")
    ap.add_argument("--apply", action="store_true",
                    help="actually remove within-class duplicates "
                         "(without this the script only reports)")
    ap.add_argument("--quarantine", type=Path, default=None,
                    help="move duplicates here instead of deleting them")
    ap.add_argument("--cross-class", choices=["report", "drop-one", "drop-all"],
                    default="report",
                    help="what to do with the same image under two labels. "
                         "report (default): never touched, listed in the CSV. "
                         "drop-one: keep one representative, delete the rest - "
                         "silently picks a label, use only if you have adjudicated. "
                         "drop-all: delete every member of the conflicting group, "
                         "so no contradictory label reaches the release")
    ap.add_argument("--out", type=Path, default=Path("duplicate_report"),
                    help="output prefix for the CSV/JSON report")
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 1

    records = scan(root)
    if not records:
        print("no images found")
        return 1

    print(f"Grouping (perceptual threshold = {args.threshold}) ...")
    uf, level = build_groups(records, args.threshold)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        groups[uf.find(i)].append(i)
    groups = {k: v for k, v in groups.items() if len(v) > 1}

    within, cross = [], []
    for members in groups.values():
        classes = {records[i]["cls"] for i in members}
        (within if len(classes) == 1 else cross).append(sorted(members))

    # Decide keep / remove inside each within-class group.
    decisions = []
    removed_per_class: dict[str, int] = defaultdict(int)
    for members in within:
        ranked = sorted(members, key=lambda i: keeper_sort_key(records[i]))
        keep, drop = ranked[0], ranked[1:]
        for i in drop:
            removed_per_class[records[i]["cls"]] += 1
            decisions.append({
                "action": "remove",
                "relpath": records[i]["relpath"],
                "cls": records[i]["cls"],
                "duplicate_of": records[keep]["relpath"],
                "level": level.get((min(keep, i), max(keep, i)), "NEAR"),
                "resolution": f'{records[i]["width"]}x{records[i]["height"]}',
                "bytes": records[i]["bytes"],
            })

    cross_rows = []
    for members in cross:
        ranked = sorted(members, key=lambda i: keeper_sort_key(records[i]))
        for i in ranked:
            cross_rows.append({
                "group": records[ranked[0]]["relpath"],
                "relpath": records[i]["relpath"],
                "cls": records[i]["cls"],
                "resolution": f'{records[i]["width"]}x{records[i]["height"]}',
            })

    # ---------------- report ----------------
    csv_path = args.out.with_suffix(".csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["action", "relpath", "cls", "duplicate_of",
                                           "level", "resolution", "bytes"])
        w.writeheader()
        w.writerows(decisions)

    cross_path = Path(str(args.out) + "_cross_class.csv")
    with open(cross_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "relpath", "cls", "resolution"])
        w.writeheader()
        w.writerows(cross_rows)

    per_class = defaultdict(lambda: {"before": 0, "duplicates": 0})
    for rec in records:
        per_class[rec["cls"]]["before"] += 1
    for cls, cnt in removed_per_class.items():
        per_class[cls]["duplicates"] = cnt

    summary = {
        "root": str(root),
        "threshold": args.threshold,
        "images_scanned": len(records),
        "within_class_groups": len(within),
        "within_class_removed": len(decisions),
        "cross_class_groups": len(cross),
        "cross_class_images": len(cross_rows),
        "by_level": {lv: sum(1 for d in decisions if d["level"] == lv)
                     for lv in ("EXACT", "PIXEL", "NEAR")},
        "per_class": {c: {**v, "after": v["before"] - v["duplicates"]}
                      for c, v in sorted(per_class.items())},
        "applied": bool(args.apply),
    }
    with open(args.out.with_suffix(".json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "=" * 74)
    print(f'{"Class":<16}{"Before":>9}{"Dupes":>9}{"After":>9}   {"Removed %":>9}')
    print("-" * 74)
    for cls, v in summary["per_class"].items():
        pct = 100.0 * v["duplicates"] / v["before"] if v["before"] else 0.0
        print(f'{cls:<16}{v["before"]:>9}{v["duplicates"]:>9}{v["after"]:>9}{pct:>11.1f}%')
    print("-" * 74)
    tot_b = sum(v["before"] for v in summary["per_class"].values())
    tot_d = sum(v["duplicates"] for v in summary["per_class"].values())
    print(f'{"TOTAL":<16}{tot_b:>9}{tot_d:>9}{tot_b - tot_d:>9}'
          f'{100.0 * tot_d / tot_b:>11.1f}%')
    print("=" * 74)
    print(f'  EXACT (byte-identical)     : {summary["by_level"]["EXACT"]}')
    print(f'  PIXEL (re-encoded copies)  : {summary["by_level"]["PIXEL"]}')
    print(f'  NEAR  (perceptual, d<={args.threshold})  : {summary["by_level"]["NEAR"]}')
    print(f'  CROSS-CLASS label conflicts: {len(cross)} groups '
          f'/ {len(cross_rows)} images  -> {cross_path}')
    print(f"  report: {csv_path}, {args.out.with_suffix('.json')}")

    # ---------------- apply ----------------
    if not args.apply:
        print("\nDRY RUN - nothing deleted. Re-run with --apply to remove.")
        return 0

    if args.quarantine:
        args.quarantine.mkdir(parents=True, exist_ok=True)

    targets = list(decisions)
    if args.cross_class != "report":
        for members in cross:
            ranked = sorted(members, key=lambda i: keeper_sort_key(records[i]))
            doomed = ranked[1:] if args.cross_class == "drop-one" else ranked
            for i in doomed:
                targets.append({"relpath": records[i]["relpath"]})

    n_done = 0
    for d in targets:
        src = root / d["relpath"]
        if not src.exists():
            continue
        if args.quarantine:
            dst = args.quarantine / d["relpath"].replace(os.sep, "__")
            shutil.move(str(src), str(dst))
        else:
            src.unlink()
        n_done += 1

    verb = "quarantined" if args.quarantine else "permanently deleted"
    print(f"\n{n_done} files {verb}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
