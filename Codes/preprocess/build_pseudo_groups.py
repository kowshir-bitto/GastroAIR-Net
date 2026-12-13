"""
Stage S1b - leakage-safe pseudo-groups from self-supervised deep embeddings.

The dataset carries no patient or video IDs, so nothing stops two frames of the
same lesion landing on opposite sides of a fold boundary and inflating the score.
Pseudo-groups are the substitute: clusters of frames that plausibly share a
source, which the splitter then keeps intact.

Why not perceptual hashing?  It was tried (see manifest_summary.json).  Union-find
over Hamming-close pairs is *single-linkage* clustering and it chains: the largest
cluster goes 4 -> 43 -> 803 -> 2371 images as the threshold moves 6 -> 8 -> 10 -> 12,
while tighter thresholds find nothing because the set is already de-duplicated.
An 803-image cluster is a transitive-closure artefact, not a lesion.

Here instead:
  * DINOv2 self-supervised embeddings - trained without labels, so the features
    describe visual content rather than ImageNet class semantics.
  * COMPLETE-linkage agglomerative clustering on cosine distance.  Every pair
    inside a cluster must be close, so chaining cannot happen by construction.
  * Clustered within class (same lesion implies same label).  Cross-class
    near-identical pairs are reported separately as candidate label conflicts,
    never silently merged.

Embeddings are cached to .npy and reused later for the R11 t-SNE/UMAP figure.

    python build_pseudo_groups.py --root "GastroPath Dataset" \
        --manifest Data/interim/manifest.csv --out Data/interim
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from torch.utils.data import DataLoader, Dataset

Image.MAX_IMAGE_PIXELS = None

# Cosine-distance thresholds to sweep. Small = only near-identical frames merge.
SWEEP = (0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30)


class ImageList(Dataset):
    def __init__(self, root: Path, relpaths: list[str], size: int):
        self.root, self.relpaths, self.size = root, relpaths, size
        # DINOv2 normalisation (ImageNet statistics).
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.relpaths)

    def __getitem__(self, i):
        with Image.open(self.root / self.relpaths[i]) as im:
            im = im.convert("RGB").resize((self.size, self.size),
                                          Image.Resampling.BICUBIC)
            x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy())
        x = x.permute(2, 0, 1).float().div_(255.0)
        return (x - self.mean) / self.std, i


@torch.no_grad()
def embed(root: Path, relpaths: list[str], model_name: str, size: int,
          batch: int, device: str) -> np.ndarray:
    import timm
    # DINOv2 checkpoints are trained at 518px; img_size interpolates the position
    # embeddings down to ours so a 224px pass stays valid.
    model = timm.create_model(model_name, pretrained=True, num_classes=0,
                              img_size=size)
    model.eval().to(device)

    loader = DataLoader(ImageList(root, relpaths, size), batch_size=batch,
                        num_workers=8, pin_memory=True, shuffle=False)
    out = []
    for k, (x, _) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16,
                            enabled=device == "cuda"):
            f = model(x)
        out.append(F.normalize(f.float(), dim=1).cpu())
        if k % 10 == 0 or k == len(loader):
            print(f"  embedded {min(k * batch, len(relpaths))}/{len(relpaths)}")
    return torch.cat(out).numpy()


def cluster_within_class(emb: np.ndarray, classes: np.ndarray,
                         threshold: float) -> np.ndarray:
    """Complete-linkage clustering per class; returns globally unique group IDs."""
    groups = np.full(len(emb), -1, dtype=np.int64)
    nxt = 0
    for cls in sorted(set(classes.tolist())):
        idx = np.flatnonzero(classes == cls)
        if len(idx) == 1:
            groups[idx[0]] = nxt
            nxt += 1
            continue
        # Cosine distance on L2-normalised vectors.
        d = np.clip(1.0 - emb[idx] @ emb[idx].T, 0.0, 2.0)
        np.fill_diagonal(d, 0.0)
        lab = AgglomerativeClustering(
            n_clusters=None, distance_threshold=threshold,
            metric="precomputed", linkage="complete").fit_predict(d)
        groups[idx] = lab + nxt
        nxt += lab.max() + 1
    return groups


def stats(groups: np.ndarray) -> dict:
    c = Counter(groups.tolist())
    multi = [g for g, n in c.items() if n > 1]
    in_multi = sum(c[g] for g in multi)
    return {
        "n_groups": len(c),
        "n_multi_groups": len(multi),
        "images_in_multi_groups": in_multi,
        "pct_in_multi_groups": round(100.0 * in_multi / len(groups), 2),
        "largest_group": max(c.values()),
        "size_histogram": dict(sorted(Counter(c.values()).items())),
    }


def cross_class_pairs(emb: np.ndarray, classes: np.ndarray,
                      relpaths: list[str], threshold: float) -> list[dict]:
    """Near-identical images carrying two different labels - a data-quality flag."""
    sim = emb @ emb.T
    np.fill_diagonal(sim, -1.0)
    i, j = np.nonzero(sim >= 1.0 - threshold)
    seen, rows = set(), []
    for a, b in zip(i, j):
        if a >= b or classes[a] == classes[b]:
            continue
        key = (int(a), int(b))
        if key in seen:
            continue
        seen.add(key)
        rows.append({"a": relpaths[a], "cls_a": classes[a],
                     "b": relpaths[b], "cls_b": classes[b],
                     "cosine_sim": round(float(sim[a, b]), 4)})
    return sorted(rows, key=lambda r: -r["cosine_sim"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="vit_small_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--size", type=int, default=224, help="multiple of 14 for DINOv2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=None,
                    help="cosine distance for the final grouping. "
                         "Omit to sweep and report only.")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    relpaths = df["relpath"].tolist()
    classes = df["cls"].to_numpy()
    args.out.mkdir(parents=True, exist_ok=True)

    cache = args.out / "dinov2_embeddings.npy"
    if cache.exists():
        emb = np.load(cache)
        print(f"loaded cached embeddings {emb.shape} from {cache}")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"embedding {len(relpaths)} images with {args.model} on {device}")
        emb = embed(args.root.resolve(), relpaths, args.model, args.size,
                    args.batch, device)
        np.save(cache, emb)
        print(f"cached embeddings {emb.shape} -> {cache}")

    print(f"\nsweeping complete-linkage cosine thresholds ...")
    sweep = {}
    for t in SWEEP:
        st = stats(cluster_within_class(emb, classes, t))
        sweep[f"{t:.2f}"] = st
        print(f"  d={t:.2f}  groups={st['n_groups']:>5}  "
              f"multi={st['n_multi_groups']:>4}  "
              f"in-multi={st['pct_in_multi_groups']:>5.1f}%  "
              f"largest={st['largest_group']:>4}")

    xc = cross_class_pairs(emb, classes, relpaths, 0.10)
    print(f"\ncross-class pairs at cosine distance <= 0.10: {len(xc)}")
    for r in xc[:10]:
        print(f"  {r['cosine_sim']:.4f}  {r['cls_a']:<13} {Path(r['a']).name:<22}"
              f" <-> {r['cls_b']:<13} {Path(r['b']).name}")
    pd.DataFrame(xc).to_csv(args.out / "cross_class_pairs.csv", index=False)

    if args.threshold is not None:
        g = cluster_within_class(emb, classes, args.threshold)
        df["pseudo_group"] = g
        df.to_csv(args.manifest, index=False)
        print(f"\nwrote pseudo_group (d={args.threshold}) into {args.manifest}")
        print(json.dumps(stats(g), indent=2))
    else:
        print("\nno --threshold given; manifest unchanged. Inspect the sweep first.")

    with open(args.out / "pseudo_group_sweep.json", "w") as fh:
        json.dump({"model": args.model, "size": args.size,
                   "chosen_threshold": args.threshold,
                   "sweep": sweep, "n_cross_class_pairs": len(xc)}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
