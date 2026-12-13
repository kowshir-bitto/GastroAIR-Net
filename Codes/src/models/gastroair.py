"""
GastroAIR-Net - the proposed model. See DESIGN_proposed_model.md for the derivation.

Design rule, forced by measurement: NO new randomly-initialised block in the
inference forward path. On this dataset a 2.4M-parameter class-attention block
cost 0.0221 macro-F1 (paired t p=0.029, negative on 5/5 folds), because 2,758
training images per fold cannot support it. So the proposed model buys accuracy
with a better prior, a better training signal and better use of data - never with
more inference capacity.

Inference parameter count is identical to swin_tiny (27.5M), which also makes the
T8 efficiency comparison fair by construction rather than by argument.

Components (each independently ablatable):

  DAP  Domain-Adaptive Pretraining. Weight initialisation only - a checkpoint
       fine-tuned on Kvasir GI endoscopy before this dataset is seen. Handled by
       `dap_checkpoint` in cfg.extra; nothing in this file changes.
  AIR  Acquisition-Invariant Regularisation. An auxiliary head predicts the six
       low-level acquisition descriptors through a gradient-reversal layer, so the
       trunk is pushed to make its embedding UNINFORMATIVE about them. Deleted
       after training - zero inference cost. This file implements it.
  CDC  Confusion-Derived Cost. Loss-side only, in losses/. Nothing here.

WHY AIR TARGETS ARE COMPUTED FROM THE INPUT TENSOR, not read from manifest.csv:
augmentation changes brightness, contrast and blur. The manifest describes the
ORIGINAL image; the network sees an AUGMENTED one. Regressing the stored values
would ask the head to predict properties the input no longer has. Computing the
descriptors from the actual batch keeps target and input consistent, and reuses
the exact definitions already used for the 0.5137 confound probe
(models/baselines.QualityFeatures), so the "did the confound shrink?" evaluation
compares like with like.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import NUM_CLASSES, ModelConfig  # noqa: E402
from models.baselines import QUALITY_FEATURE_NAMES, QualityFeatures  # noqa: E402

BACKBONES = {
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "swin_small": "swin_small_patch4_window7_224",
}
N_QUALITY = len(QUALITY_FEATURE_NAMES)


class GradientReversal(torch.autograd.Function):
    """
    Identity forward, negated-and-scaled gradient backward.

    The auxiliary head therefore learns to predict acquisition descriptors as well
    as it can, while the trunk receives the OPPOSITE gradient and learns to make
    that prediction impossible. Standard domain-adversarial trick (Ganin et al.),
    used here against acquisition statistics rather than a domain label - which is
    what makes it applicable when there is only one centre and no domain labels.
    """

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


class RunningStandardiser(nn.Module):
    """
    Standardises the six descriptors with statistics estimated on TRAIN batches.

    The raw descriptors live on wildly different scales - Laplacian variance runs
    into the hundreds while FOV fill is ~0.85 - so an unstandardised MSE would be
    almost entirely a blur-regression loss and the other five would contribute
    nothing. Statistics update only in train mode, so validation and test never
    influence them.
    """

    def __init__(self, dim: int, momentum: float = 0.05):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("inited", torch.zeros(1))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                m = x.mean(0)
                v = x.var(0, unbiased=False).clamp_min(1e-8)
                if self.inited.item() == 0:
                    self.mean.copy_(m)
                    self.var.copy_(v)
                    self.inited.fill_(1)
                else:
                    self.mean.mul_(1 - self.momentum).add_(self.momentum * m)
                    self.var.mul_(1 - self.momentum).add_(self.momentum * v)
        return (x - self.mean) / self.var.sqrt()


class GastroAIRNet(nn.Module):
    """
    Swin trunk + linear head, plus an optional adversarial acquisition head.

    forward returns the contract dict. With AIR on it additionally carries
    'air_loss' (a scalar the loss adds) and 'air_pred'/'air_target' for the
    diagnostic in S11. With AIR off the module is numerically identical to
    swin_tiny, which is itself verified bit-exact against the timm baseline on all
    5 folds - so any delta is attributable to AIR alone.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        import timm

        self.cfg = cfg
        key = str(cfg.extra.get("backbone", "swin_tiny"))
        self.backbone = timm.create_model(BACKBONES.get(key, key),
                                          pretrained=cfg.pretrained,
                                          num_classes=0)
        self.dim = self.backbone.num_features
        self.head = nn.Linear(self.dim, cfg.num_classes)

        # DAP: load a Kvasir-adapted trunk if one was produced. Classifier weights
        # are intentionally NOT loaded - Kvasir has a different label space.
        ckpt = cfg.extra.get("dap_checkpoint")
        if ckpt:
            self.load_dap_checkpoint(Path(ckpt))

        self.use_air = bool(cfg.extra.get("use_air", False))
        if self.use_air:
            self.quality = QualityFeatures()
            self.air_std = RunningStandardiser(N_QUALITY)
            hidden = int(cfg.extra.get("air_hidden", 256))
            self.air_head = nn.Sequential(
                nn.Linear(self.dim, hidden), nn.GELU(),
                nn.Linear(hidden, N_QUALITY))
            self.air_lambda_max = float(cfg.extra.get("air_lambda", 0.3))
            self.air_weight = float(cfg.extra.get("air_weight", 1.0))
            # Ramped over this many epochs. A reversal at full strength from step
            # 0 wrecks the pretrained features - the same failure mode that killed
            # the attention block, so it is ramped rather than switched on.
            self.air_ramp_epochs = int(cfg.extra.get("air_ramp_epochs", 10))
            self._epoch = 0

    # -- DAP ---------------------------------------------------------------
    def load_dap_checkpoint(self, path: Path) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = sd.get("model", sd.get("state_dict", sd))
        sd = {k.replace("backbone.", "", 1): v for k, v in sd.items()
              if not k.startswith(("head.", "air_head.", "fc."))}
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        kept = len(sd) - len(unexpected)
        print(f"  DAP: loaded {kept}/{len(sd)} trunk tensors from {path.name} "
              f"({len(missing)} missing, {len(unexpected)} unexpected)")

    # -- AIR ---------------------------------------------------------------
    def set_epoch(self, epoch: int) -> None:
        """Trainer calls this so the reversal strength can ramp."""
        self._epoch = int(epoch)

    def _air_lambda(self) -> float:
        if self.air_ramp_epochs <= 0:
            return self.air_lambda_max
        return self.air_lambda_max * min(1.0, self._epoch / self.air_ramp_epochs)

    def forward(self, x) -> dict:
        f = self.backbone.forward_features(x)
        if f.dim() == 4:
            f = f.flatten(1, 2)                     # (B, H, W, C) -> (B, N, C)
        pooled = f.mean(dim=1)
        out = {"features": pooled, "logits": self.head(pooled)}

        if self.use_air and self.training:
            with torch.no_grad():
                target = self.quality(x)            # (B, 6) raw descriptors
            target = self.air_std(target)
            pred = self.air_head(
                GradientReversal.apply(pooled, self._air_lambda()))
            out["air_loss"] = self.air_weight * F.mse_loss(pred, target)
            out["air_pred"] = pred.detach()
            out["air_target"] = target.detach()
        return out


def gastroair(cfg: ModelConfig | None = None) -> GastroAIRNet:
    return GastroAIRNet(cfg or ModelConfig(name="gastroair"))


GASTROAIR_REGISTRY = {"gastroair": gastroair}


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4, 3, 224, 224)

    off = GastroAIRNet(ModelConfig(name="gastroair", pretrained=False)).eval()
    on = GastroAIRNet(ModelConfig(name="gastroair", pretrained=False,
                                 extra={"use_air": True})).eval()
    on.backbone.load_state_dict(off.backbone.state_dict())
    on.head.load_state_dict(off.head.state_dict())
    with torch.no_grad():
        a, b = off(x)["logits"], on(x)["logits"]
    print(f"AIR off vs on in eval(): identical = {torch.allclose(a, b, atol=1e-6)}"
          f"  (AIR must be training-only, zero inference cost)")

    m = GastroAIRNet(ModelConfig(name="gastroair", pretrained=False,
                                 extra={"use_air": True})).train()
    for ep in (0, 5, 10, 20):
        m.set_epoch(ep)
        o = m(x)
        print(f"  epoch {ep:>2}  lambda {m._air_lambda():.3f}  "
              f"air_loss {o['air_loss'].item():.4f}")
    o["logits"].sum().backward()
    n_inf = sum(p.numel() for k, p in m.named_parameters()
                if not k.startswith(("air_head", "air_std")))
    print(f"inference params {n_inf/1e6:.2f}M   total incl. AIR head "
          f"{sum(p.numel() for p in m.parameters())/1e6:.2f}M")
    print(f"descriptors: {QUALITY_FEATURE_NAMES}")
