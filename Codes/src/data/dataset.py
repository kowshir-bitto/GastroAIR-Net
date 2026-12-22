"""
Stage S3 - the one place a DataLoader is built.

    train_loader, val_loader, test_loader, meta = build_loaders(cfg, fold)

Every loader yields (images, labels, indices) exactly as contracts.DatasetFactory
specifies: float32 (B, 3, H, W) ImageNet-normalised images, int64 (B,) labels,
int64 (B,) row indices into the fold's ordered sample list.  `indices` is what
makes probs.npy row i joinable to sample_ids.csv row i.

Splits are READ, never computed: data/splits.load_splits(fold) reads the frozen
Data/splits/folds.csv.  Calling a splitter here would silently break the paired
statistics in T7, because two models would no longer be scored on the same
partition (PLAN.md 3.1).

Augmentation and balancing touch the TRAIN loader only (PLAN.md 3.3).  val and
test are shuffle=False, drop_last=False, resize-only, natural class
distribution, and therefore byte-identical on every re-evaluation - which is
what lets a stored probs.npy be trusted months later.

MIXUP / CUTMIX AND THE LABEL DTYPE
----------------------------------
The contract fixes labels at int64, so soft targets cannot travel in the label
slot.  When cfg.mixup_alpha or cfg.cutmix_alpha is > 0 the train loader
therefore yields a FOUR-tuple:

    (images, labels, indices, soft)      soft: float32 (B, 5), rows sum to 1

Elements 0..2 keep their contract meaning; `labels` is soft.argmax(1), i.e. the
dominant class, so a consumer that ignores element 3 still trains on a sane
hard target.  When both alphas are 0 - the DataConfig default - the loader
yields the plain three-tuple and nothing about it is unusual.

The trainer detects this without guessing:

    * meta["soft_targets"] is True/False and meta["batch_arity"] is 4/3,
      known before the first batch is drawn;
    * unpack_batch(batch) returns (images, labels, indices, soft_or_None) for
      either arity, so one loop body handles both.

val and test never mix, so their arity is always 3.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

# Make `from contracts import ...` work whether this file is imported as
# data.dataset or run directly as a script.
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler, default_collate

from contracts import CLASS_NAMES, IMAGE_ROOTS, NUM_CLASSES, SPLITS_CSV, DataConfig
from data.splits import load_splits
from data.transforms import AUGMENT_MODES, build_transform, describe_transform

BALANCE_MODES = ("none", "weighted_sampler", "class_weights")

# CutMix box centres are drawn from the middle 80 % of the canvas.  A box landing
# on the black letterbox would carry no evidence from the donor image while the
# area-based lambda still credits the donor with part of the label, which is a
# silently wrong target.  Keeping the centre inland bounds that error.
CUTMIX_CENTRE_MARGIN = 0.10


# --------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------

class GastroDataset(Dataset):
    """
    One split of one fold.  Row order is the order in folds.csv, preserved by
    load_splits, so position == the `indices` the loaders emit == the row a
    prediction lands on in probs.npy.
    """

    def __init__(self, frame, image_root: Path, transform):
        self.relpaths = [str(p) for p in frame["relpath"].tolist()]
        self.labels = frame["label"].to_numpy(dtype=np.int64)
        self.image_root = Path(image_root)
        self.transform = transform
        if len(self.relpaths) != len(self.labels):
            raise ValueError("relpath/label length mismatch in split frame")

    def __len__(self) -> int:
        return len(self.relpaths)

    def path_of(self, i: int) -> Path:
        return self.image_root / self.relpaths[i]

    def set_augmentation_seed(self, seed: int) -> None:
        """Reseed the albumentations RNGs - called per DataLoader worker."""
        setter = getattr(self.transform, "set_random_seed", None)
        if setter is not None:
            setter(int(seed) % (2 ** 31))

    def __getitem__(self, i: int):
        path = self.path_of(i)
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(
                f"cannot read image {path!s} (relpath {self.relpaths[i]!r} under "
                f"root {self.image_root!s}) - wrong DataConfig.image_root, or the "
                "root was never built")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self.transform(image=rgb)["image"]
        return (image,
                torch.tensor(int(self.labels[i]), dtype=torch.int64),
                torch.tensor(int(i), dtype=torch.int64))


# --------------------------------------------------------------------------
# balancing
# --------------------------------------------------------------------------

def class_counts(labels: np.ndarray) -> list[int]:
    """Per-class counts in CLASS_NAMES order - never bincount-of-whatever order."""
    labels = np.asarray(labels, dtype=np.int64)
    return [int((labels == c).sum()) for c in range(NUM_CLASSES)]


def inverse_frequency_weights(counts) -> np.ndarray:
    """
    Inverse-frequency class weights, (5,) float32, normalised to mean 1.

    Mean 1 rather than sum 1 keeps the loss on the same scale as unweighted CE,
    so lr and weight decay transfer between the weighted and unweighted rows of
    T4 without retuning.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.shape != (NUM_CLASSES,):
        raise ValueError(f"counts must have shape ({NUM_CLASSES},), got {counts.shape}")
    raw = 1.0 / np.maximum(counts, 1.0)
    return (raw / raw.mean()).astype(np.float32)


# --------------------------------------------------------------------------
# mixup / cutmix
# --------------------------------------------------------------------------

def _cutmix_box(height: int, width: int, lam: float):
    """
    A CutMix box of area fraction (1 - lam), centred inland.  Returns
    (y1, y2, x1, x2) and the lambda implied by the box's *clipped* area.

    Sampling uses torch's RNG rather than numpy's because DataLoader seeds
    torch per worker but leaves numpy's global state duplicated across forks.
    """
    ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_h = int(round(height * ratio))
    cut_w = int(round(width * ratio))
    lo_y, hi_y = int(height * CUTMIX_CENTRE_MARGIN), int(height * (1 - CUTMIX_CENTRE_MARGIN))
    lo_x, hi_x = int(width * CUTMIX_CENTRE_MARGIN), int(width * (1 - CUTMIX_CENTRE_MARGIN))
    cy = int(torch.randint(lo_y, max(hi_y, lo_y + 1), (1,)).item())
    cx = int(torch.randint(lo_x, max(hi_x, lo_x + 1), (1,)).item())

    y1, y2 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, height)
    x1, x2 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, width)
    area = (y2 - y1) * (x2 - x1)
    return y1, y2, x1, x2, 1.0 - area / float(height * width)


class MixCollate:
    """
    Batch-level Mixup/CutMix, wired in as the TRAIN loader's collate_fn.

    Doing it in collate rather than in the training step keeps the trainer
    identical for every model and keeps the mixing off the GPU critical path.
    A plain class (not a closure) so it survives pickling to worker processes.

    CutMix is unusually safe on this dataset: every frame carries the same
    letterbox geometry and nothing in the pipeline translates, so a box at
    (y, x) in the donor lands at (y, x) in the host - padding onto padding,
    mucosa onto mucosa.  RandomResizedCrop makes the two apertures only
    approximately aligned rather than exactly, which is why the crop scale is
    kept conservative in transforms.py.
    """

    def __init__(self, mixup_alpha: float = 0.0, cutmix_alpha: float = 0.0,
                 num_classes: int = NUM_CLASSES):
        self.mixup_alpha = float(mixup_alpha)
        self.cutmix_alpha = float(cutmix_alpha)
        self.num_classes = int(num_classes)
        if self.mixup_alpha < 0 or self.cutmix_alpha < 0:
            raise ValueError("mixup_alpha and cutmix_alpha must be >= 0")

    @property
    def active(self) -> bool:
        return self.mixup_alpha > 0 or self.cutmix_alpha > 0

    def _draw_lambda(self, alpha: float) -> float:
        beta = torch.distributions.Beta(torch.tensor(alpha), torch.tensor(alpha))
        return float(beta.sample().item())

    def __call__(self, samples):
        images, labels, indices = default_collate(samples)
        soft = torch.zeros((labels.shape[0], self.num_classes), dtype=torch.float32)
        soft.scatter_(1, labels.view(-1, 1), 1.0)

        if not self.active or images.shape[0] < 2:
            return images, labels, indices, soft

        if self.mixup_alpha > 0 and self.cutmix_alpha > 0:
            use_cutmix = bool(torch.rand(1).item() < 0.5)
        else:
            use_cutmix = self.cutmix_alpha > 0
        alpha = self.cutmix_alpha if use_cutmix else self.mixup_alpha
        lam = self._draw_lambda(alpha)

        perm = torch.randperm(images.shape[0])
        if use_cutmix:
            h, w = images.shape[-2], images.shape[-1]
            y1, y2, x1, x2, lam = _cutmix_box(h, w, lam)
            images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        else:
            images = lam * images + (1.0 - lam) * images[perm]

        soft = lam * soft + (1.0 - lam) * soft[perm]
        # Dominant class, so element 1 stays a usable int64 hard label for any
        # consumer that ignores the soft targets.
        hard = soft.argmax(dim=1).to(torch.int64)
        return images.contiguous(), hard, indices, soft


def unpack_batch(batch):
    """
    (images, labels, indices, soft_or_None) for a batch of either arity.

    The trainer can then write one loop body for mixed and unmixed loaders:

        for batch in train_loader:
            images, labels, indices, soft = unpack_batch(batch)
            target = soft if soft is not None else labels
    """
    if len(batch) == 4:
        images, labels, indices, soft = batch
        return images, labels, indices, soft
    if len(batch) == 3:
        images, labels, indices = batch
        return images, labels, indices, None
    raise ValueError(f"expected a 3- or 4-element batch, got {len(batch)}")


# --------------------------------------------------------------------------
# loaders
# --------------------------------------------------------------------------

def _worker_init(worker_id: int) -> None:
    """
    Give each worker its own augmentation RNG and stop cv2 oversubscribing.

    A forked worker inherits the parent's albumentations generators, so without
    the reseed every worker would replay the identical augmentation sequence and
    the real augmentation diversity would be batch_size/num_workers, not
    batch_size.  torch.initial_seed() is already per-worker and advances every
    epoch, so deriving from it keeps the run reproducible from the trainer's one
    torch seed.  cv2's internal thread pool multiplied by num_workers is pure
    contention on an 8-worker loader.
    """
    cv2.setNumThreads(0)
    seed = int(torch.initial_seed() % (2 ** 32))
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "set_augmentation_seed"):
        info.dataset.set_augmentation_seed(seed)


def _probe_files(dataset: GastroDataset) -> None:
    """
    Stat three images up front so a wrong image_root fails in build_loaders
    instead of thirty seconds into epoch 0 inside a worker traceback.
    """
    n = len(dataset)
    if n == 0:
        return
    for i in (0, n // 2, n - 1):
        path = dataset.path_of(i)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path!s} is missing. image_root={dataset.image_root!s} does not "
                "hold the relpaths listed in folds.csv")


def build_loaders(cfg: DataConfig, fold: int, splits_path=SPLITS_CSV):
    """
    (train_loader, val_loader, test_loader, meta) for one fold.

    See the module docstring for the mixup batch arity.  `meta` carries the
    fold's relpaths, per-split class counts and class weights, so the trainer
    and RunWriter never re-read folds.csv and cannot disagree with this
    function about row order.
    """
    if cfg.image_root not in IMAGE_ROOTS:
        raise ValueError(
            f"image_root {cfg.image_root!r} unknown; choose from "
            f"{sorted(IMAGE_ROOTS)} (clahe_wb exists on disk but PLAN.md 3.8 "
            "rejects it)")
    if cfg.balance not in BALANCE_MODES:
        raise ValueError(f"balance must be one of {BALANCE_MODES}, got {cfg.balance!r}")
    if cfg.augment not in AUGMENT_MODES:
        raise ValueError(f"augment must be one of {AUGMENT_MODES}, got {cfg.augment!r}")
    if int(cfg.batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.batch_size}")

    root = IMAGE_ROOTS[cfg.image_root]
    if not root.is_dir():
        raise FileNotFoundError(f"image root {root!s} does not exist")

    train_df, val_df, test_df = load_splits(int(fold), splits_path)

    train_tf = build_transform(cfg.augment, cfg.img_size)
    eval_tf = build_transform("none", cfg.img_size)
    train_ds = GastroDataset(train_df, root, train_tf)
    val_ds = GastroDataset(val_df, root, eval_tf)
    test_ds = GastroDataset(test_df, root, eval_tf)
    for ds in (train_ds, val_ds, test_ds):
        _probe_files(ds)

    train_counts = class_counts(train_ds.labels)
    weights = inverse_frequency_weights(train_counts)

    sampler = None
    if cfg.balance == "weighted_sampler":
        # replacement=True is what actually rebalances: without it the sampler
        # only permutes the same natural distribution.
        per_sample = torch.as_tensor(weights[train_ds.labels], dtype=torch.double)
        sampler = WeightedRandomSampler(per_sample, num_samples=len(train_ds),
                                        replacement=True)

    collate = MixCollate(cfg.mixup_alpha, cfg.cutmix_alpha)
    num_workers = max(0, int(cfg.num_workers))
    common = dict(num_workers=num_workers,
                  pin_memory=torch.cuda.is_available(),
                  worker_init_fn=_worker_init if num_workers > 0 else None,
                  persistent_workers=num_workers > 0)
    # Dropping a ragged tail keeps BatchNorm and the mixing statistics sane, but
    # only when there is more than one batch to drop from.
    drop_last = len(train_ds) >= 2 * int(cfg.batch_size)

    train_loader = DataLoader(
        train_ds, batch_size=int(cfg.batch_size),
        shuffle=sampler is None, sampler=sampler, drop_last=drop_last,
        collate_fn=collate if collate.active else None, **common)
    val_loader = DataLoader(val_ds, batch_size=int(cfg.batch_size), shuffle=False,
                            drop_last=False, **common)
    # Test is read once per run, so persistent workers here would just park
    # num_workers idle processes for the whole of training.
    test_loader = DataLoader(test_ds, batch_size=int(cfg.batch_size), shuffle=False,
                             drop_last=False, **{**common, "persistent_workers": False})

    # Expected per-class draws per epoch. Under a weighted sampler the natural
    # counts no longer describe what the model sees, and T1/T5 need the number
    # that was actually trained on.
    if sampler is None:
        effective = [float(c) for c in train_counts]
    else:
        share = weights * np.asarray(train_counts, dtype=np.float64)
        effective = (share / share.sum() * len(train_ds)).tolist()

    meta = {
        "fold": int(fold),
        "class_names": list(CLASS_NAMES),
        "image_root": cfg.image_root,
        "image_root_path": str(root),
        "img_size": int(cfg.img_size),
        "batch_size": int(cfg.batch_size),
        "augment": cfg.augment,
        "balance": cfg.balance,
        "sampler": "weighted_random" if sampler is not None else "none",
        "drop_last_train": bool(drop_last),
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "train_counts": train_counts,
        "val_counts": class_counts(val_ds.labels),
        "test_counts": class_counts(test_ds.labels),
        "train_counts_effective": [round(v, 2) for v in effective],
        "class_weights": weights,
        "train_relpaths": list(train_ds.relpaths),
        "val_relpaths": list(val_ds.relpaths),
        "test_relpaths": list(test_ds.relpaths),
        "train_labels": train_ds.labels.copy(),
        "val_labels": val_ds.labels.copy(),
        "test_labels": test_ds.labels.copy(),
        "mixup_alpha": float(cfg.mixup_alpha),
        "cutmix_alpha": float(cfg.cutmix_alpha),
        "soft_targets": bool(collate.active),
        "batch_arity": 4 if collate.active else 3,
        "transform_train": describe_transform(train_tf),
        "transform_eval": describe_transform(eval_tf),
    }
    return train_loader, val_loader, test_loader, meta


class DatasetFactory:
    """Object form of build_loaders, for callers typed against the Protocol."""

    def build_loaders(self, cfg: DataConfig, fold: int):
        return build_loaders(cfg, fold)


# --------------------------------------------------------------------------
# smoke test CLI
# --------------------------------------------------------------------------

def _describe_batch(name: str, batch) -> None:
    images, labels, indices, soft = unpack_batch(batch)
    print(f"  {name:<5} images {tuple(images.shape)} {images.dtype} "
          f"[{images.min():.3f}, {images.max():.3f}]  "
          f"labels {tuple(labels.shape)} {labels.dtype}  "
          f"indices {tuple(indices.shape)} {indices.dtype}")
    if soft is not None:
        print(f"        soft   {tuple(soft.shape)} {soft.dtype}  "
              f"row sums in [{soft.sum(1).min():.4f}, {soft.sum(1).max():.4f}]  "
              f"max weight {soft.max():.3f}")


def _test_label_sequence(loader) -> torch.Tensor:
    return torch.cat([b[1] for b in loader])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--image-root", default="raw", choices=sorted(IMAGE_ROOTS))
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--balance", default="weighted_sampler", choices=BALANCE_MODES)
    ap.add_argument("--augment", default="standard", choices=AUGMENT_MODES)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--cutmix", type=float, default=0.0)
    args = ap.parse_args()

    cfg = DataConfig(image_root=args.image_root, img_size=args.img_size,
                     batch_size=args.batch_size, num_workers=args.num_workers,
                     balance=args.balance, augment=args.augment,
                     mixup_alpha=args.mixup, cutmix_alpha=args.cutmix)
    print(f"cfg: {cfg}")
    train_loader, val_loader, test_loader, meta = build_loaders(cfg, args.fold)

    print(f"fold {meta['fold']}  n_train={meta['n_train']}  "
          f"n_val={meta['n_val']}  n_test={meta['n_test']}  "
          f"sampler={meta['sampler']}  batch_arity={meta['batch_arity']}")
    for key in ("train_counts", "train_counts_effective", "val_counts", "test_counts"):
        print(f"  {key:<24} " + "  ".join(
            f"{c}={v}" for c, v in zip(CLASS_NAMES, meta[key])))
    cw = meta["class_weights"]
    print(f"  class_weights            {np.round(cw, 4).tolist()}  "
          f"dtype={cw.dtype} shape={cw.shape} mean={cw.mean():.6f}")

    print("one batch per loader:")
    _describe_batch("train", next(iter(train_loader)))
    _describe_batch("val", next(iter(val_loader)))
    _describe_batch("test", next(iter(test_loader)))

    print("checks:")
    n_test = meta["n_test"]
    ok_len = len(meta["test_relpaths"]) == n_test
    print(f"  [{'ok' if ok_len else 'FAIL'}] len(meta['test_relpaths'])="
          f"{len(meta['test_relpaths'])} == n_test={n_test}")

    first = _test_label_sequence(test_loader)
    second = _test_label_sequence(test_loader)
    ok_det = bool(torch.equal(first, second)) and first.numel() == n_test
    print(f"  [{'ok' if ok_det else 'FAIL'}] test_loader label sequence identical "
          f"over two passes ({first.numel()} labels)")

    # The relpath at row i must carry the label the loader emitted at row i,
    # otherwise sample_ids.csv would be misjoined to probs.npy.
    ok_join = bool(torch.equal(first, torch.as_tensor(meta["test_labels"])))
    print(f"  [{'ok' if ok_join else 'FAIL'}] loader order matches "
          "meta['test_labels'] / meta['test_relpaths']")

    val_first = _test_label_sequence(val_loader)
    ok_val = bool(torch.equal(val_first, torch.as_tensor(meta["val_labels"])))
    print(f"  [{'ok' if ok_val else 'FAIL'}] val_loader order matches "
          "meta['val_labels']")

    if not (ok_len and ok_det and ok_join and ok_val):
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["GastroDataset", "MixCollate", "DatasetFactory", "BALANCE_MODES",
           "build_loaders", "unpack_batch", "class_counts",
           "inverse_frequency_weights"]
