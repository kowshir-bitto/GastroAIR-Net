"""
DAP - Domain-Adaptive Pretraining, component 1 of GastroAIR-Net.

    ImageNet-1k  ->  [this script: HyperKvasir 23-class]  ->  GastroPath 5-class

WHY. Measured on this project: a Vision Mamba trained from scratch reached macro-F1
0.683 where an ImageNet-pretrained Swin-T reached 0.843 on the same fold. The prior,
not the architecture, is the binding constraint on 4,598 images. ImageNet is natural
images; endoscopy is pink, specular, letterboxed and low-texture, so an ImageNet
prior spends part of the downstream budget just learning what endoscopy looks like.

WHY HYPERKVASIR SPECIFICALLY, and not just "more data". Its label set contains the
exact distinctions this dataset fails at. The measured confusion matrix over five
swin_tiny folds says the dominant error is Gerd -> Gerd Normal (16.0 %), i.e. reflux
oesophagitis read as a normal oesophagus. HyperKvasir contains:

    esophagitis-a        322   Los Angeles grade A reflux oesophagitis
    esophagitis-b-d      208   grades B-D
    z-line               746   normal gastro-oesophageal junction
    barretts (+short)     75   a GERD complication
    polyps               822
    dyed-lifted-polyps   802   polyp interventions
    cecum / pylorus     1606   normal anatomy

Learning esophagitis-a vs z-line IS the Gerd vs Gerd-Normal skill, with 530 labelled
oesophagitis images instead of the 962 total Gerd images available downstream. That is
a targeted transfer, not a generic one.

The classifier head is thrown away; only the trunk transfers, because the label
spaces differ. Accuracy printed here is a sanity signal that the trunk learned
something, NOT a result for the paper - the train/valid/test split is a third-party
re-split of the official release and is not used for any reported number.

    python Codes/scripts/dap_pretrain.py --epochs 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))

DATA = ROOT / "Data" / "external" / "hyperkvasir" / "extracted"
OUT = ROOT / "Outputs" / "dap"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class HyperKvasir(Dataset):
    """
    Folder-per-class reader with the SAME normalisation as the downstream pipeline.

    Augmentation is kept deliberately mild and matched to what data/transforms.py
    does downstream. Endoscopy frames are letterboxed, so aggressive affine or
    large crops drag black padding into the middle of the view; the point here is
    to build a transferable prior, not to squeeze the last point out of a dataset
    whose numbers are never reported.
    """

    def __init__(self, root: Path, classes: list[str], size: int, train: bool):
        self.samples = []
        for ci, c in enumerate(classes):
            for p in sorted((root / c).glob("*.jpg")):
                self.samples.append((p, ci))
        self.size, self.train = size, train
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(path) as im:
            im = im.convert("RGB")
            if self.train:
                # Random resized crop with a conservative scale floor, then flips.
                w, h = im.size
                s = np.random.uniform(0.7, 1.0)
                r = np.random.uniform(0.85, 1.18)
                cw = min(w, int(round((w * h * s * r) ** 0.5)))
                ch = min(h, int(round((w * h * s / r) ** 0.5)))
                x0 = np.random.randint(0, w - cw + 1)
                y0 = np.random.randint(0, h - ch + 1)
                im = im.crop((x0, y0, x0 + cw, y0 + ch))
            im = im.resize((self.size, self.size), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8).copy()
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        if self.train:
            if np.random.rand() < 0.5:
                x = torch.flip(x, dims=[2])
            if np.random.rand() < 0.5:
                x = torch.flip(x, dims=[1])
            if np.random.rand() < 0.3:                # mild brightness/contrast
                x = (x * np.random.uniform(0.9, 1.1)).clamp(0, 1)
        return (x - self.mean) / self.std, y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="lower than the downstream 3e-4: this fine-tunes an "
                         "already-good ImageNet trunk and should not wreck it")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--min-class", type=int, default=20,
                   help="drop classes with fewer training images than this; with "
                        "5-9 examples a class contributes noise, and the head is "
                        "discarded anyway so nothing downstream depends on it")
    ap.add_argument("--backbone", default="swin_tiny_patch4_window7_224")
    ap.add_argument("--out", type=Path, default=OUT / "swin_tiny_hyperkvasir.pt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not DATA.is_dir():
        print(f"error: {DATA} not found - download HyperKvasir first", file=sys.stderr)
        return 1
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    counts = {d.name: len(list(d.glob("*.jpg")))
              for d in sorted((DATA / "train").iterdir()) if d.is_dir()}
    classes = [c for c, n in counts.items() if n >= args.min_class]
    dropped = {c: n for c, n in counts.items() if n < args.min_class}
    print(f"HyperKvasir: {len(classes)} classes kept, {len(dropped)} dropped "
          f"(<{args.min_class} imgs): {dropped}")

    tr = HyperKvasir(DATA / "train", classes, args.img_size, True)
    va = HyperKvasir(DATA / "valid", classes, args.img_size, False)
    print(f"train {len(tr)}  valid {len(va)}  device {device}")

    trl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, drop_last=True,
                     num_workers=args.num_workers, pin_memory=True)
    val = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                     num_workers=args.num_workers, pin_memory=True)

    import timm
    model = timm.create_model(args.backbone, pretrained=True,
                              num_classes=len(classes)).to(device)

    # Inverse-frequency class weights: HyperKvasir runs 918 down to 22 images, and
    # an unweighted loss would let the head ignore the rare oesophagitis grades -
    # which are the classes this transfer exists for.
    freq = np.array([counts[c] for c in classes], dtype=np.float64)
    w = (freq.sum() / (len(freq) * freq))
    cls_w = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    steps = max(1, len(trl))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps, pct_start=0.15)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_acc, best_state, history = -1.0, None, []
    t0 = time.time()

    for ep in range(args.epochs):
        model.train()
        tot = seen = corr = 0
        for x, y in trl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                out = model(x)
                loss = F.cross_entropy(out.float(), y, weight=cls_w,
                                       label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * y.numel(); seen += y.numel()
            corr += (out.argmax(1) == y).sum().item()

        model.eval()
        vc = vn = 0
        with torch.no_grad():
            for x, y in val:
                x, y = x.to(device), y.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=device == "cuda"):
                    o = model(x)
                vc += (o.argmax(1) == y).sum().item(); vn += y.numel()
        va_acc = vc / max(vn, 1)
        history.append({"epoch": ep, "train_loss": tot / seen,
                        "train_acc": corr / seen, "val_acc": va_acc})
        flag = ""
        if va_acc > best_acc:
            best_acc = va_acc
            # Trunk only. The head maps to HyperKvasir's label space and would be
            # meaningless - and actively harmful - downstream.
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()
                          if not k.startswith("head.")}
            flag = "  *best"
        print(f"  epoch {ep:>3}  loss {tot/seen:.4f}  train_acc {corr/seen:.4f}  "
              f"val_acc {va_acc:.4f}  {(time.time()-t0)/60:.1f} min{flag}", flush=True)

    torch.save(best_state, args.out)
    with open(args.out.with_suffix(".json"), "w") as fh:
        json.dump({"backbone": args.backbone, "classes": classes,
                   "dropped_classes": dropped, "best_val_acc": best_acc,
                   "epochs": args.epochs, "lr": args.lr,
                   "batch_size": args.batch_size, "img_size": args.img_size,
                   "n_train": len(tr), "n_valid": len(va),
                   "minutes": (time.time() - t0) / 60,
                   "note": "trunk weights only; head discarded. val_acc is a "
                           "sanity signal on a third-party re-split, not a "
                           "reported result.",
                   "history": history}, fh, indent=2)
    print(f"\nbest val_acc {best_acc:.4f} over {len(classes)} HyperKvasir classes")
    print(f"trunk saved -> {args.out}")
    print(f"use it with: --set model.extra.dap_checkpoint={args.out}  (or in the YAML)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
