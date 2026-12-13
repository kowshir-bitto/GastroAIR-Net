"""
THE INTERFACE CONTRACT.  Every module in Codes/src implements against this file.

Nothing here contains logic.  It fixes the shapes, names, file layout and call
signatures so independently written modules compose without negotiation.  If a
change is needed, change it HERE first, then update the implementations.

Read this before writing any module.

--------------------------------------------------------------------------------
GROUND TRUTH THAT IS ALREADY FIXED (do not re-derive, do not re-generate)
--------------------------------------------------------------------------------
Dataset            4,598 JPG, 512x512, 5 classes, letterboxed (~85 % FOV fill).
CLASS_NAMES        Fixed order below.  Label index = position in this tuple.
                   NEVER infer label order from directory listing order.
Manifest           Data/interim/manifest.csv - one row per image, authoritative.
                   Columns include: relpath, cls, blur_lap_var, brightness,
                   contrast, saturation, specular_frac, fov_frac, phash, dhash,
                   pixel_sha1, dup_group, pseudo_group.
pseudo_group       3,576 leakage groups, DINOv2 + complete linkage at cosine
                   d=0.15.  A group must never straddle a fold boundary.
Image roots        raw   : "GastroPath Dataset"
                   clahe : "Data/processed/clahe"
                   (clahe_wb exists but is REJECTED - do not use.)
Splits             Data/splits/folds.csv - generated ONCE, then read-only.
Confound floor     Quality-only RF = 0.5137 grouped accuracy. A baseline row.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

# --------------------------------------------------------------------------
# 1. CONSTANTS
# --------------------------------------------------------------------------

CLASS_NAMES: tuple[str, ...] = (
    "Cancer", "Gerd", "Gerd Normal", "Polyp", "Polyp Normal",
)
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

N_FOLDS = 5
SPLIT_SEED = 42            # the one seed that defines the folds, forever

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT_ROOT / "Data" / "interim" / "manifest.csv"
SPLITS_CSV = PROJECT_ROOT / "Data" / "splits" / "folds.csv"
RUNS_DIR = PROJECT_ROOT / "Outputs" / "runs"
REGISTRY_CSV = PROJECT_ROOT / "Outputs" / "registry.csv"
EXCEL_PATH = PROJECT_ROOT / "Outputs" / "GastroAIR_Results.xlsx"

IMAGE_ROOTS: dict[str, Path] = {
    "raw": PROJECT_ROOT / "GastroPath Dataset",
    "clahe": PROJECT_ROOT / "Data" / "processed" / "clahe",
}

# Clinical cost matrix for the cost-sensitive loss.
# COST[true][pred] - penalty for predicting `pred` when truth is `true`.
# Missing a cancer is the worst outcome; calling something cancer when it is not
# costs a needless biopsy, which is bad but recoverable.  Confusing the two
# normal classes is nearly harmless.  Rows/cols follow CLASS_NAMES order.
COST_MATRIX: tuple[tuple[float, ...], ...] = (
    #            Cancer  Gerd  GerdNorm  Polyp  PolypNorm      <- predicted
    (0.0, 6.0, 8.0, 6.0, 8.0),        # true Cancer     - misses are critical
    (2.0, 0.0, 2.5, 2.0, 2.5),        # true Gerd
    (1.5, 1.5, 0.0, 1.5, 0.3),        # true Gerd Normal
    (2.0, 2.0, 3.0, 0.0, 3.0),        # true Polyp
    (1.5, 1.5, 0.3, 1.5, 0.0),        # true Polyp Normal
)


# --------------------------------------------------------------------------
# 2. SPLITS  -  Data/splits/folds.csv
# --------------------------------------------------------------------------
# Exactly one row per image, 4,598 rows. Columns:
#   relpath        str   joins to manifest.relpath
#   cls            str   one of CLASS_NAMES
#   label          int   CLASS_TO_IDX[cls]
#   pseudo_group   int   copied from manifest
#   fold           int   0..4  - the fold in which this image is TEST
# Derivation: for fold k, test = (fold == k), and the remaining 4 folds are
# split into train/val by a further group-aware stratified draw, recorded as:
#   val_fold       int   0..4  - the fold in which this image is VAL
# so for fold k: test = fold==k, val = val_fold==k, train = everything else.
# This keeps val group-disjoint from both train and test.

SPLIT_COLUMNS = ("relpath", "cls", "label", "pseudo_group", "fold", "val_fold")


# --------------------------------------------------------------------------
# 3. DATA
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class DataConfig:
    image_root: str = "raw"          # key into IMAGE_ROOTS
    img_size: int = 224
    batch_size: int = 32
    num_workers: int = 8
    # Balancing is TRAIN-FOLD ONLY. Never applied to val or test.
    balance: str = "none"            # none | weighted_sampler | class_weights
    augment: str = "standard"        # none | standard | strong
    mixup_alpha: float = 0.0         # 0 disables
    cutmix_alpha: float = 0.0        # 0 disables


class DatasetFactory(Protocol):
    """Codes/src/data/dataset.py must expose this."""

    def build_loaders(self, cfg: DataConfig, fold: int):
        """
        Returns (train_loader, val_loader, test_loader, meta).

        Each loader yields (images, labels, indices):
            images  float32 (B, 3, H, W), normalised
            labels  int64   (B,)
            indices int64   (B,)  row index into the fold's ordered sample list,
                                  so predictions can be joined back to relpaths.

        meta is a dict carrying at least:
            test_relpaths  list[str]  ordered to match test_loader iteration
            train_counts   list[int]  per-class counts actually used in train
            class_weights  np.ndarray (5,) float32, for cfg.balance="class_weights"

        Rules:
          * test_loader and val_loader use deterministic order, shuffle=False,
            no augmentation, natural class distribution.
          * augmentation and balancing touch train_loader only.
        """
        ...


# --------------------------------------------------------------------------
# 4. MODELS
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    name: str = "gastroair"
    img_size: int = 224
    patch_size: int = 16
    embed_dim: int = 384
    depth: int = 12
    num_classes: int = NUM_CLASSES
    drop_path: float = 0.1
    pretrained: bool = False         # baselines only
    # Component switches - this is how the ablation is expressed. The live
    # proposed model uses cfg.extra ("use_air", "dap_checkpoint") instead; these
    # two fields are retained because older run config.yaml files carry them and
    # ModelConfig(**cfg) must still parse them.
    use_class_attention: bool = True
    use_evidential_head: bool = True
    ssm_backend: str = "auto"        # auto | cuda | pytorch
    extra: dict = field(default_factory=dict)


class ClassifierModel(Protocol):
    """
    Every model - baseline, ablation variant, proposed - satisfies this.
    Codes/src/models/factory.py exposes  build_model(cfg: ModelConfig).

    forward(x) returns a dict, NOT a bare tensor. Required key:

        "logits"    float32 (B, 5)

    Optional keys, present only when the model produces them:

        "evidence"  float32 (B, 5)  non-negative Dirichlet evidence
        "alpha"     float32 (B, 5)  evidence + 1
        "features"  float32 (B, D)  penultimate embedding, for R11 t-SNE
        "attn"      float32 (B, 5, N)  class-attention weights over N tokens,
                                       for the R7 interpretability figure

    Returning a dict keeps the training loop identical across every model, so
    the evidential head does not need a special-cased trainer.
    """

    def forward(self, x) -> dict: ...


# --------------------------------------------------------------------------
# 5. LOSSES
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class LossConfig:
    name: str = "cost_evidential"     # ce | weighted_ce | focal | cost_evidential
    label_smoothing: float = 0.0
    class_weights: tuple[float, ...] | None = None
    # cost_evidential only
    use_cost_matrix: bool = True
    kl_weight: float = 1.0            # annealed by the trainer
    kl_anneal_epochs: int = 10


class LossFn(Protocol):
    """
    Codes/src/losses/factory.py exposes  build_loss(cfg: LossConfig).

    __call__(outputs: dict, targets: Tensor, epoch: int) -> (loss, parts)

        outputs  the model's forward dict
        targets  int64 (B,)
        epoch    0-based, so KL annealing is the loss's business not the loop's
        loss     scalar tensor with grad
        parts    dict[str, float] of named components for history.csv,
                 e.g. {"ce": 0.81, "kl": 0.04, "cost": 0.12}
    """

    def __call__(self, outputs: dict, targets, epoch: int): ...


# --------------------------------------------------------------------------
# 6. RUN ARTIFACTS  -  the non-negotiable part
# --------------------------------------------------------------------------
# run_id = "{model}__{dataset}__f{fold}__s{seed}"
#          e.g. "gastroair__dap_air__gastropath__f0__s42"
#
# Outputs/runs/<run_id>/ is IMMUTABLE. If it exists, the runner must refuse to
# overwrite it. Every figure and table is regenerated from these files, never
# from a live model object.

RUN_FILES = {
    "config.yaml":     "frozen config snapshot                        -> T2",
    "probs.npy":       "(N,5) float32 predicted probabilities         -> R1-R4,R10,T3,T4,T7,T9",
    "labels.npy":      "(N,)  int64 ground truth                      -> everything",
    "sample_ids.csv":  "relpath per row, keeps rows joinable          -> R12",
    "features.npy":    "(N,D) float32 penultimate embeddings          -> R11",
    "evidence.npy":    "(N,5) float32, evidential models only         -> uncertainty",
    "uncertainty.npy": "(N,)  float32 predictive uncertainty          -> R10,T9",
    "history.csv":     "per-epoch loss/metrics/lr                     -> curves",
    "metrics.json":    "all scalar metrics for this run               -> T3-T6,T8,T9",
    "efficiency.json": "params, FLOPs, latency, peak VRAM             -> T8,R9",
    "checkpoint.pt":   "best weights by val macro-F1                  -> R7,re-eval",
    "env.json":        "package versions, GPU, source hash            -> reproducibility",
}

# One appended row per run. Never rewritten in place.
REGISTRY_COLUMNS = (
    "run_id", "model", "variant", "dataset", "image_root", "fold", "seed",
    "n_train", "n_val", "n_test",
    "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
    "macro_f1", "weighted_f1", "auc_macro_ovr", "auc_weighted_ovr",
    "ece", "brier", "mean_uncertainty", "expected_cost",
    "params_m", "gflops", "latency_ms", "peak_vram_mb", "train_minutes",
    "epochs_run", "best_epoch", "timestamp", "status", "artifact_dir", "notes",
)


@dataclass(frozen=True)
class RunConfig:
    """Everything needed to reproduce one run. Serialised to config.yaml."""
    model: ModelConfig
    data: DataConfig
    loss: LossConfig
    fold: int
    seed: int = 42
    dataset: str = "gastropath"
    variant: str = ""          # ablation label, e.g. "dap", "air", "dap_air"
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 5
    amp: bool = True
    early_stop_patience: int = 15
    notes: str = ""

    @property
    def run_id(self) -> str:
        """
        "{model}[__{variant}]__{dataset}__f{fold}__s{seed}"

        variant MUST be part of the id. Every ablation row is the same class
        under different ModelConfig flags, so all four share model.name
        "gastroair"; without the variant segment the second row collides with
        the first and RunWriter refuses it. Keep variant filesystem-safe.
        """
        v = f"__{self.variant}" if self.variant else ""
        return (f"{self.model.name}{v}__{self.dataset}"
                f"__f{self.fold}__s{self.seed}")


class RunWriter(Protocol):
    """
    Codes/src/engine/run_writer.py exposes:

        writer = RunWriter(cfg: RunConfig)        raises if run dir exists
        writer.log_epoch(epoch: int, **scalars)   appends to history.csv
        writer.finish(probs, labels, relpaths, *, features=None,
                      evidence=None, uncertainty=None, efficiency=None,
                      checkpoint_state=None, extra_metrics=None)
            computes every metric, writes all RUN_FILES, appends the
            registry row, and returns the metrics dict.

    finish() is the ONLY place metrics are computed, so a metric never differs
    between two runs because of a local reimplementation.
    """
    ...


# --------------------------------------------------------------------------
# 7. METRICS  -  Codes/src/analysis/metrics.py
# --------------------------------------------------------------------------

def _metric_names() -> tuple[str, ...]:
    """
    compute_all(probs, labels, cost_matrix=None, uncertainty=None) -> dict
    returns exactly these keys, plus per-class entries
    "precision_<i>", "recall_<i>", "f1_<i>", "support_<i>", "auc_<i>".
    """
    return (
        "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
        "macro_f1", "weighted_f1", "auc_macro_ovr", "auc_weighted_ovr",
        "ece", "mce", "brier", "nll", "expected_cost", "mean_uncertainty",
    )


ECE_BINS = 15          # fixed so every reported ECE is comparable


# --------------------------------------------------------------------------
# 8. EXCEL REPORT  -  Codes/src/analysis/excel_report.py
# --------------------------------------------------------------------------
# Reads ONLY Outputs/registry.csv and Outputs/runs/*/ . Never retrains.
# Rebuilt from scratch on every call, so it is always consistent with runs/.
# One sheet per entry; sheet order is the order below.

EXCEL_SHEETS = (
    "README",              # what each sheet is, how it was produced
    "Registry",            # every run ever, one row - REGISTRY_COLUMNS
    "PerFold_Detail",      # model x fold x every metric, long form
    "Dataset_Stats",       # class counts, quality metrics, group stats
    "Confound_Probe",      # the 0.5137 acquisition floor
    "T1_Preprocessing",
    "T2_Hyperparameters",
    "T3_PerClass_Proposed",
    "T4_Model_Comparison",
    "T5_Ablation",
    "T6_CrossDataset",
    "T7_Significance",
    "T8_Efficiency",
    "T9_Calibration",
    "T10_SOTA",
)


# --------------------------------------------------------------------------
# 9. HOUSE RULES
# --------------------------------------------------------------------------
# * Label order is CLASS_NAMES. Never sorted(), never os.listdir() order.
# * Read splits from SPLITS_CSV. Never call a splitter at training time.
# * Balancing/augmentation: train fold only.
# * A run directory that exists is never re-entered - new seed or new variant.
# * Metrics come from analysis/metrics.compute_all. No local reimplementations.
# * Seed torch, numpy and random; set deterministic where it is free.
# * float32 on disk for probs/features; float64 only inside metric maths.
# * No absolute paths in committed code - derive from PROJECT_ROOT.

__all__ = [
    "CLASS_NAMES", "NUM_CLASSES", "CLASS_TO_IDX", "N_FOLDS", "SPLIT_SEED",
    "PROJECT_ROOT", "MANIFEST", "SPLITS_CSV", "RUNS_DIR", "REGISTRY_CSV",
    "EXCEL_PATH", "IMAGE_ROOTS", "COST_MATRIX", "SPLIT_COLUMNS", "RUN_FILES",
    "REGISTRY_COLUMNS", "EXCEL_SHEETS", "ECE_BINS",
    "DataConfig", "ModelConfig", "LossConfig", "RunConfig",
    "DatasetFactory", "ClassifierModel", "LossFn", "RunWriter",
]
