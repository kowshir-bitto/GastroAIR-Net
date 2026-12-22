"""
DINOv2 embeddings for any image folder, with exactly the preprocessing of
Codes/preprocess/build_pseudo_groups.py (224 px bicubic resize, ImageNet
normalisation, vit_small_patch14_reg4_dinov2.lvd142m, L2-normalised output).

Writes <out>.npy (float32, N x 384) and <out>.csv (relpath, cls) in sorted path
order, so the overlap and residual-similarity audits compare like with like.

    python embed_images.py --root "GastroPath Dataset" --out Data/audit/gastropath
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MODEL = "vit_small_patch14_reg4_dinov2.lvd142m"


class ImageList(Dataset):
    def __init__(self, files, size):
        self.files, self.size = files, size
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as im:
            im = im.convert("RGB").resize((self.size, self.size), Image.Resampling.BICUBIC)
            x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy())
        x = x.permute(2, 0, 1).float().div_(255.0)
        return (x - self.mean) / self.std


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    import timm

    files = sorted(p for p in args.root.rglob("*") if p.suffix.lower() in EXTS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=args.size)
    model.eval().to(device)
    loader = DataLoader(ImageList(files, args.size), batch_size=args.batch,
                        num_workers=args.workers, shuffle=False)
    out = []
    for k, x in enumerate(loader, 1):
        out.append(F.normalize(model(x.to(device)).float(), dim=1).cpu())
        if k % 10 == 0:
            print(f"  {min(k * args.batch, len(files))}/{len(files)}", flush=True)
    emb = torch.cat(out).numpy().astype(np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".npy"), emb)
    with open(args.out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["relpath", "cls"])
        for p in files:
            rel = p.relative_to(args.root)
            w.writerow([rel.as_posix(), rel.parts[0] if len(rel.parts) > 1 else ""])
    print("wrote", args.out.with_suffix(".npy"), emb.shape)


if __name__ == "__main__":
    main()
