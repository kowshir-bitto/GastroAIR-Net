"""
Stage S4 - the comparison baselines, plus the acquisition-confound floor.

Two kinds of model live here and both satisfy contracts.ClassifierModel, i.e.
forward() returns a dict with "logits" and "features" rather than a bare tensor:

  TimmBaseline        ResNet50, EfficientNet-B0, ViT-S/16, Swin-T, DeiT-S/16.
                      timm builds the trunk with num_classes=0 so its own
                      classifier is dropped, and a fresh nn.Linear is attached
                      here.  Doing it this way rather than through
                      forward_head(pre_logits=True) means "features" is by
                      construction exactly the tensor the head consumes, for
                      every architecture, with no per-model head plumbing.

  LinearProbeQuality  the 0.5137 acquisition-statistics floor of PLAN.md 3.7,
                      expressed as a torch model.

Why the quality probe is a torch module and not a pasted sklearn number
----------------------------------------------------------------------
PLAN.md 3.7 publishes a Random Forest on six low-level quality descriptors
(FOV-restricted Laplacian variance, brightness, contrast, saturation, specular
fraction, FOV fill) as an explicit baseline row in T4: any proposed model must
beat acquisition statistics alone by a wide margin, and that margin is the part
of the score attributable to image content.

Transcribing 0.5137 into the table would make it the one number in T4 that came
from a different splitter, a different preprocessing path and a different metric
implementation - exactly the kind of asymmetry a reviewer attacks.  So the probe
is rebuilt as a network that recomputes those six numbers from the batch tensor
inside forward() and classifies from those six numbers alone.  It then trains,
evaluates and reports through the identical loaders, folds, loss, metric suite
and run-artifact path as every other row, and its T4 number is comparable by
construction.  It still cannot see pathology: six scalars per image is far too
narrow a channel for anything but acquisition statistics.

Its accuracy is not required to reproduce 0.5137 - the reference is a 400-tree
Random Forest under StratifiedGroupKFold, which is non-linear and differently
regularised.  The two are reported side by side in the Confound_Probe sheet.
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:                 # runnable from the project root
    sys.path.insert(0, str(_SRC))

import timm
import torch
import torch.nn as nn

from contracts import ModelConfig

# Short name -> the timm 1.0.28 entrypoint, verified present in
# timm.list_models() rather than assumed.
TIMM_BASELINES: dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "vit_small": "vit_small_patch16_224",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "deit_small": "deit_small_patch16_224",
}

# These three tie position embeddings / window grids to the input resolution and
# so must be told cfg.img_size; the two convnets accept any size and reject the
# kwarg outright.
_SIZE_SENSITIVE = ("vit_small", "swin_tiny", "deit_small")

QUALITY_PROBE = "linear_probe_quality"

# Everything this module can build.  factory.py reads it, so the two files
# cannot drift apart.
BASELINE_NAMES: tuple[str, ...] = tuple(TIMM_BASELINES) + (QUALITY_PROBE,)

# The six descriptors, in the order confound_probe.py and the manifest use.
QUALITY_FEATURE_NAMES = ("blur_lap_var", "brightness", "contrast",
                         "saturation", "specular_frac", "fov_frac")

# The loader hands us normalised tensors, and the quality descriptors are only
# meaningful on 0..255 pixels, so the probe has to invert the normalisation.
# ImageNet statistics are the default because that is what the timm baselines
# need; override through cfg.extra if data/transforms.py ever changes them.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Luma weights, and the FOV / specular thresholds, copied from
# preprocess/build_manifest.py so the features keep the same definition.
_LUMA = (0.299, 0.587, 0.114)
_FOV_THRESHOLD = 10.0
_SPECULAR_THRESHOLD = 245.0


# --------------------------------------------------------------------------
# timm baselines
# --------------------------------------------------------------------------

class TimmBaseline(nn.Module):
    """A timm trunk with its classifier removed and ours bolted on."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.name not in TIMM_BASELINES:
            raise KeyError(f"{cfg.name!r} is not a timm baseline; "
                           f"expected one of {tuple(TIMM_BASELINES)}")

        self.name = cfg.name
        kwargs = {
            "pretrained": cfg.pretrained,
            "num_classes": 0,          # drop timm's head, keep the pooling
            "drop_path_rate": cfg.drop_path,
        }
        if cfg.name in _SIZE_SENSITIVE:
            kwargs["img_size"] = cfg.img_size

        self.trunk = timm.create_model(TIMM_BASELINES[cfg.name], **kwargs)
        # head_hidden_size is the pooled width timm's own classifier would see;
        # num_features is the pre-pool channel count and coincides with it for
        # all five of these, but prefer the explicit attribute where present.
        self.feature_dim = int(getattr(self.trunk, "head_hidden_size", None)
                               or self.trunk.num_features)
        self.head = nn.Linear(self.feature_dim, cfg.num_classes)

    def forward(self, x) -> dict:
        features = self.trunk(x)
        return {"logits": self.head(features), "features": features}


# --------------------------------------------------------------------------
# the acquisition-confound floor
# --------------------------------------------------------------------------

class QualityFeatures(nn.Module):
    """
    The six PLAN.md 3.7 descriptors, recomputed from a normalised batch.

    Every statistic is restricted to the illuminated field of view, because the
    frames are letterboxed and whole-canvas statistics would be dominated by the
    black padding - the same reasoning, and the same thresholds, as
    preprocess/build_manifest.quality_metrics.

    Absolute values will not match the manifest column for column: the manifest
    measured 512x512 originals and this sees whatever the loader produced
    (224x224, possibly augmented), which rescales the Laplacian variance in
    particular.  That is acceptable and in fact the honest choice - the probe
    must see exactly the tensor every other model sees.  It does mean train-time
    augmentation perturbs the descriptors, which is a regulariser here, not a
    bug; val and test are un-augmented per the DataConfig contract.

    Kept differentiable (no torch.no_grad) so input-gradient attribution still
    works on this model, even though it holds no parameters.
    """

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.register_buffer("norm_mean",
                             torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("norm_std",
                             torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("luma",
                             torch.tensor(_LUMA, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x) -> torch.Tensor:
        rgb = (x * self.norm_std + self.norm_mean).clamp(0.0, 1.0) * 255.0
        grey = (rgb * self.luma).sum(dim=1)                     # (B, H, W)

        fov = (grey > _FOV_THRESHOLD).to(grey.dtype)
        n_fov = fov.sum(dim=(1, 2)).clamp_min(1.0)
        fov_frac = fov.mean(dim=(1, 2))

        brightness = (grey * fov).sum(dim=(1, 2)) / n_fov
        dev = grey - brightness.view(-1, 1, 1)
        # Population variance over FOV pixels only, matching numpy's ddof=0.
        contrast = torch.sqrt(((dev * dev) * fov).sum(dim=(1, 2)) / n_fov + 1e-12)

        mx = rgb.amax(dim=1)
        mn = rgb.amin(dim=1)
        sat = (mx - mn) / mx.clamp_min(1e-6)
        saturation = (sat * fov).sum(dim=(1, 2)) / n_fov

        specular = (((grey > _SPECULAR_THRESHOLD).to(grey.dtype) * fov)
                    .sum(dim=(1, 2)) / n_fov)

        # 4-neighbour Laplacian, variance taken over FOV interior pixels.
        lap = (grey[:, :-2, 1:-1] + grey[:, 2:, 1:-1]
               + grey[:, 1:-1, :-2] + grey[:, 1:-1, 2:]
               - 4.0 * grey[:, 1:-1, 1:-1])
        inner = fov[:, 1:-1, 1:-1]
        n_inner = inner.sum(dim=(1, 2)).clamp_min(1.0)
        lap_mean = (lap * inner).sum(dim=(1, 2)) / n_inner
        lap_dev = lap - lap_mean.view(-1, 1, 1)
        blur = ((lap_dev * lap_dev) * inner).sum(dim=(1, 2)) / n_inner

        return torch.stack([blur, brightness, contrast,
                            saturation, specular, fov_frac], dim=1)


class LinearProbeQuality(nn.Module):
    """
    Classifies from the six acquisition descriptors and nothing else.

    Scale conditioning before the classifier: Laplacian variance spans orders of
    magnitude so it goes through log1p, brightness and contrast are divided by
    255, the remaining three are already fractions.  A BatchNorm1d then does the
    job sklearn's StandardScaler would - fitted on train batches, frozen running
    statistics at eval, so nothing leaks out of the training fold.

    cfg.extra keys, all optional:
        hidden      sequence of widths for a non-linear probe.  Empty (default)
                    keeps it strictly linear, matching the model's name.  The
                    published 0.5137 reference is a Random Forest, so a linear
                    map may sit below it; hidden=[32] gives the floor enough
                    capacity for a like-for-like comparison when T4 wants one.
        norm_mean   3-tuple, the loader's normalisation mean, if not ImageNet.
        norm_std    3-tuple, likewise.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        extra = cfg.extra or {}
        self.name = cfg.name
        self.quality = QualityFeatures(
            mean=tuple(extra.get("norm_mean", IMAGENET_MEAN)),
            std=tuple(extra.get("norm_std", IMAGENET_STD)),
        )
        self.norm = nn.BatchNorm1d(len(QUALITY_FEATURE_NAMES))

        widths = list(extra.get("hidden", ()))
        layers, dim = [], len(QUALITY_FEATURE_NAMES)
        for w in widths:
            layers += [nn.Linear(dim, int(w)), nn.GELU()]
            dim = int(w)
        self.body = nn.Sequential(*layers) if layers else nn.Identity()
        self.feature_dim = dim
        self.head = nn.Linear(dim, cfg.num_classes)

    def quality_features(self, x) -> torch.Tensor:
        """Raw, un-standardised descriptors - for the Confound_Probe sheet."""
        return self.quality(x)

    @staticmethod
    def _condition(raw: torch.Tensor) -> torch.Tensor:
        """Put the six descriptors on comparable scales before the classifier."""
        blur, bright, contrast, sat, spec, fov = raw.unbind(dim=1)
        return torch.stack([
            torch.log1p(blur.clamp_min(0.0)),   # spans 21..several thousand
            bright / 255.0,
            contrast / 255.0,
            sat, spec, fov,                     # already fractions in [0, 1]
        ], dim=1)

    def forward(self, x) -> dict:
        scaled = self._condition(self.quality(x))
        if self.training and scaled.shape[0] < 2:
            # A batch variance needs two samples; a ragged final train batch of
            # one must not crash the run, so borrow the running statistics.
            self.norm.eval()
            scaled = self.norm(scaled)
            self.norm.train()
        else:
            scaled = self.norm(scaled)
        features = self.body(scaled)
        return {"logits": self.head(features), "features": features}


# --------------------------------------------------------------------------

def build_baseline(cfg: ModelConfig) -> nn.Module:
    """Build any model this file owns.  factory.build_model delegates here."""
    if cfg.name == QUALITY_PROBE:
        return LinearProbeQuality(cfg)
    if cfg.name in TIMM_BASELINES:
        return TimmBaseline(cfg)
    raise KeyError(f"unknown baseline {cfg.name!r}; available: {BASELINE_NAMES}")
