"""
Exact and near-duplicate image-overlap audit between two image collections.

Used for the revision of the GastroPath / GastroAIR-Net manuscript to answer:
  * GastroPath  vs GastroEndoNet (previously published, same hospital)
  * HyperKvasir (DAP pretraining) vs GastroVision (external evaluation)
  * within-collection near-duplicate pairs (e.g. GastroVision fine-tune train/test)

Dependencies: numpy and Pillow only (no GPU, no torch).

Each image is decoded to RGB and fingerprinted three ways:
  sha1   SHA-1 of the decoded RGB pixels           -> byte-exact pixel copies
  phash  64-bit DCT perceptual hash of the FOV crop -> robust to resize/re-encode
  dhash  64-bit gradient hash of the FOV crop
The FOV crop removes the black letterbox around the circular/octagonal endoscopic
field, so re-cropped or re-padded copies of the same frame still match.

Tiers reported for every image of collection A against all of collection B:
  exact       identical decoded pixels (same SHA-1)
  near-exact  pHash <= 2 and dHash <= 2  (the threshold used to curate GastroPath)
  near-dup    pHash <= 8 and dHash <= 12, confirmed by Pearson r >= 0.90 between
              64x64 grey thumbnails of the two FOV crops

Usage
  python audit_overlap.py --a DIR_A --b DIR_B --out out_dir [--name-a X --name-b Y]
  python audit_overlap.py --a DIR_A --out out_dir            # within-A audit
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
T_NEAR_EXACT = (2, 2)
T_NEAR_DUP = (8, 12)
R_CONFIRM = 0.90


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n).reshape(1, n)
    i = np.arange(n).reshape(n, 1)
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[:, 0] *= 1.0 / np.sqrt(2)
    return m * np.sqrt(2.0 / n)


_D32 = _dct_matrix(32)


def _pack(bits: np.ndarray) -> int:
    return int.from_bytes(np.packbits(bits.astype(np.uint8).ravel()).tobytes(), "big")


def fov_crop(rgb: np.ndarray, thr: int = 20) -> np.ndarray:
    g = rgb.mean(axis=2)
    mask = g > thr
    rows = np.where(mask.mean(axis=1) > 0.05)[0]
    cols = np.where(mask.mean(axis=0) > 0.05)[0]
    if len(rows) < 16 or len(cols) < 16:
        return rgb
    return rgb[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def fingerprint(path: str):
    try:
        im = Image.open(path).convert("RGB")
    except Exception as exc:
        return {"path": path, "error": str(exc)}
    rgb = np.asarray(im)
    sha1 = hashlib.sha1(rgb.tobytes()).hexdigest()
    crop = Image.fromarray(fov_crop(rgb)).convert("L")
    g32 = np.asarray(crop.resize((32, 32), Image.BILINEAR), dtype=np.float64)
    dct = _D32.T @ g32 @ _D32
    low = dct[:8, :8].ravel()
    phash = _pack(low > np.median(low[1:]))
    g98 = np.asarray(crop.resize((9, 8), Image.BILINEAR), dtype=np.float64)
    dhash = _pack(g98[:, 1:] > g98[:, :-1])
    thumb = np.asarray(crop.resize((64, 64), Image.BILINEAR), dtype=np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    return {"path": path, "sha1": sha1, "phash": phash, "dhash": dhash,
            "thumb": thumb.astype(np.float16), "h": rgb.shape[0], "w": rgb.shape[1]}


def scan(root: Path, workers: int):
    files = sorted(str(p) for p in root.rglob("*") if p.suffix.lower() in EXTS)
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(fingerprint, files, chunksize=32))
    bad = [o for o in out if "error" in o]
    good = [o for o in out if "error" not in o]
    return good, bad


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _as_bytes(vals):
    return np.array([v.to_bytes(8, "big") for v in vals], dtype="S8").view(np.uint8).reshape(-1, 8)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,8) uint8, b: (m,8) uint8 -> (n,m) uint8 Hamming distances."""
    out = np.zeros((a.shape[0], b.shape[0]), dtype=np.uint8)
    for k in range(8):
        out += _POP[np.bitwise_xor(a[:, k:k + 1], b[None, :, k])]
    return out


def compare(A, B, same: bool, chunk: int = 512):
    pa, da = _as_bytes([x["phash"] for x in A]), _as_bytes([x["dhash"] for x in A])
    pb, db = _as_bytes([x["phash"] for x in B]), _as_bytes([x["dhash"] for x in B])
    tb = np.stack([x["thumb"] for x in B]).astype(np.float32)
    sha_b = {}
    for j, x in enumerate(B):
        sha_b.setdefault(x["sha1"], []).append(j)
    rows, pairs = [], []
    for s in range(0, len(A), chunk):
        hp = hamming_matrix(pa[s:s + chunk], pb).astype(np.int16)
        hd = hamming_matrix(da[s:s + chunk], db).astype(np.int16)
        for r in range(hp.shape[0]):
            i = s + r
            p, d = hp[r].copy(), hd[r].copy()
            if same:
                p[: i + 1] = 999
                d[: i + 1] = 999
            score = p.astype(np.int32) * 100 + d.astype(np.int32)
            j = int(np.argmin(score))
            exact = [k for k in sha_b.get(A[i]["sha1"], []) if not same or k > i]
            near_exact = np.where((p <= T_NEAR_EXACT[0]) & (d <= T_NEAR_EXACT[1]))[0]
            cand = np.where((p <= T_NEAR_DUP[0]) & (d <= T_NEAR_DUP[1]))[0]
            conf = []
            if len(cand):
                ta = A[i]["thumb"].astype(np.float32)
                r_ = tb[cand] @ ta / ta.size
                conf = [int(c) for c, rv in zip(cand, r_) if rv >= R_CONFIRM]
                for c, rv in zip(cand, r_):
                    if rv >= R_CONFIRM:
                        pairs.append((A[i]["path"], B[c]["path"], int(p[c]), int(d[c]), float(rv)))
            rows.append({"path": A[i]["path"], "nn_path": B[j]["path"],
                         "nn_phash": int(p[j]), "nn_dhash": int(d[j]),
                         "exact": len(exact) > 0, "near_exact": len(near_exact) > 0,
                         "near_dup": len(conf) > 0 or len(near_exact) > 0 or len(exact) > 0})
    return rows, pairs


def cls_of(path: str, root: Path) -> str:
    rel = Path(path).relative_to(root)
    return rel.parts[-2] if len(rel.parts) > 1 else "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ra = Path(args.a)
    A, badA = scan(ra, args.workers)
    same = args.b is None
    rb = ra if same else Path(args.b)
    B, badB = (A, badA) if same else scan(rb, args.workers)
    rows, pairs = compare(A, B, same)

    per_class = {}
    for r in rows:
        c = cls_of(r["path"], ra)
        pc = per_class.setdefault(c, {"n": 0, "exact": 0, "near_exact": 0, "near_dup": 0})
        pc["n"] += 1
        for k in ("exact", "near_exact", "near_dup"):
            pc[k] += int(r[k])
    tot = {k: sum(v[k] for v in per_class.values()) for k in ("n", "exact", "near_exact", "near_dup")}
    nn_p = np.array([r["nn_phash"] for r in rows if r["nn_phash"] < 999])
    in_pairs = {x for pr in pairs for x in pr[:2]}
    summary = {
        "a": args.name_a, "b": args.name_b if not same else args.name_a,
        "mode": "within" if same else "between",
        "n_a": len(A), "n_b": len(B), "unreadable_a": len(badA), "unreadable_b": len(badB),
        "thresholds": {"near_exact_phash_dhash": T_NEAR_EXACT, "near_dup_phash_dhash": T_NEAR_DUP,
                       "near_dup_confirm_pearson_r": R_CONFIRM},
        "totals": tot, "per_class_of_a": per_class,
        "n_confirmed_pairs": len(pairs),
        "n_images_in_confirmed_pairs": len(in_pairs),
        "nn_phash_quantiles": {q: float(np.quantile(nn_p, q)) for q in (0.01, 0.05, 0.25, 0.5)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path_a", "path_b", "phash", "dhash", "pearson_r"])
        w.writerows(pairs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
