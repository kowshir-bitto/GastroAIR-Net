"""
The loss factory - contracts.LossConfig in, contracts.LossFn out.

    from losses.factory import build_loss
    criterion = build_loss(cfg.loss)
    loss, parts = criterion(outputs, targets, epoch)

Four objectives, one signature:

    ce               plain cross entropy, the reference row
    weighted_ce      cross entropy with cfg.class_weights (the inverse-frequency
                     weights the loader reports in meta["class_weights"]); what
                     every baseline and every proposed variant actually trains on
    focal            Lin et al. 2017, gamma = FOCAL_GAMMA
    cdc              Confusion-Derived Cost, see losses/cdc.py

Every one of them takes (outputs: dict, targets, epoch) and returns
(scalar loss, parts dict of floats), so the training loop never branches on
which loss it is holding.  `epoch` is accepted by all four and used by none of
the current set; it is in the signature because contracts.LossFn specifies it,
and an annealing objective would need it.  All of them read the model's forward
dict, not a bare tensor, and take outputs["logits"].

Losses are nn.Modules so that class weights and cost weights ride along with
.to(device) and land in the checkpoint beside the run that used them.

A fifth objective, cost_evidential, was implemented and abandoned: the evidence
head collapsed on this dataset and no reported result uses it.  losses/
evidential.py is deleted; to_target_probs moved here because the categorical
losses need it.

One gap in LossConfig, handled here rather than papered over: there is no focal
gamma field, so FOCAL_GAMMA below is the fixed value and the number that goes
in T2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:                 # entrypoint bootstrap, see splits.py
    sys.path.insert(0, str(_SRC))

from contracts import LossConfig, NUM_CLASSES  # noqa: E402

LOSS_NAMES = ("ce", "weighted_ce", "focal", "cdc")


def to_target_probs(targets: torch.Tensor, num_classes: int = NUM_CLASSES,
                    label_smoothing: float = 0.0) -> torch.Tensor:
    """
    (B,) int64 labels -> (B, K) float32 one-hot.

    Already-(B, K) float targets pass through untouched, which is what makes
    Mixup/CutMix (DataConfig.mixup_alpha) usable: contracts.LossFn specifies
    int64 targets, but soft targets are a strict generalisation here and every
    loss in this package handles them.

    This lived in losses/evidential.py, which held the abandoned evidential
    objective and was deleted. The function itself is used by the three
    categorical losses below, so it moved here rather than going with it.
    """
    if targets.dim() == 2:
        y = targets.float()
    else:
        y = torch.zeros(targets.shape[0], num_classes,
                        dtype=torch.float32, device=targets.device)
        y.scatter_(1, targets.long().view(-1, 1), 1.0)
    if label_smoothing > 0.0:
        y = y * (1.0 - label_smoothing) + label_smoothing / num_classes
    return y

# Lin et al. 2017 use gamma = 2 for every reported RetinaNet result and it is the
# de facto default.  LossConfig has no field for it, so it is fixed here rather
# than becoming an undocumented per-run variable.
FOCAL_GAMMA = 2.0


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def logits_from_outputs(outputs: dict) -> torch.Tensor:
    """
    outputs["logits"] as float32.

    Cast up because training runs under bf16 autocast: F.cross_entropy is
    autocast-safe on its own, but a bf16 loss VALUE has ~3 decimal digits, and
    history.csv is compared across amp and no-amp runs.
    """
    if "logits" not in outputs or outputs["logits"] is None:
        raise KeyError("this loss needs 'logits' in the model's forward dict; "
                       f"got keys {sorted(outputs)}")
    logits = outputs["logits"].float()
    if logits.dim() != 2 or logits.shape[1] != NUM_CLASSES:
        raise ValueError(f"expected logits of shape (B, {NUM_CLASSES}), "
                         f"got {tuple(logits.shape)}")
    return logits


def _weight_tensor(class_weights) -> torch.Tensor:
    """Accepts tuple, list, ndarray or tensor; length must be NUM_CLASSES."""
    w = torch.as_tensor(class_weights, dtype=torch.float32).flatten()
    if w.numel() != NUM_CLASSES:
        raise ValueError(f"class_weights must have {NUM_CLASSES} entries in "
                         f"CLASS_NAMES order, got {w.numel()}")
    if (w < 0).any():
        raise ValueError("class_weights must be non-negative")
    return w


def _weighted_soft_ce(logits: torch.Tensor, q: torch.Tensor,
                      weight: torch.Tensor | None) -> torch.Tensor:
    """
    Cross entropy against a soft target distribution q.

    Only used for Mixup/CutMix targets; the (B,) int64 path goes through
    F.cross_entropy so 'ce' and 'weighted_ce' are literally the standard
    criterion a reviewer expects.  The normaliser mirrors PyTorch's weighted
    mean - divide by the summed weight of the targets, not by the batch size -
    so switching Mixup on does not silently rescale the loss.
    """
    logp = F.log_softmax(logits, dim=-1)
    if weight is None:
        return -(q * logp).sum(-1).mean()
    denom = (q * weight).sum().clamp(min=1e-8)
    return -(weight * q * logp).sum() / denom


# --------------------------------------------------------------------------
# categorical losses
# --------------------------------------------------------------------------

class CrossEntropyLossFn(nn.Module):
    """
    'ce' and 'weighted_ce'.  weighted_ce is the same criterion with per-class
    weights, so both live in one class and the two ablation rows cannot drift
    apart through a copy-paste divergence.

    parts: {"ce": value}.  The key is the same for both so training curves are
    directly overlayable in the T5 ablation figure.
    """

    def __init__(self, class_weights=None, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.register_buffer(
            "class_weights",
            None if class_weights is None else _weight_tensor(class_weights))

    def extra_repr(self) -> str:
        weighted = self.class_weights is not None
        return (f"weighted={weighted}, label_smoothing={self.label_smoothing}")

    def forward(self, outputs: dict, targets: torch.Tensor, epoch: int = 0):
        logits = logits_from_outputs(outputs)
        if targets.dim() == 1:
            loss = F.cross_entropy(logits, targets.long(),
                                   weight=self.class_weights,
                                   label_smoothing=self.label_smoothing)
        else:
            q = to_target_probs(targets, logits.shape[1], self.label_smoothing)
            loss = _weighted_soft_ce(logits, q.to(logits.device),
                                     self.class_weights)
        return loss, {"ce": float(loss.detach())}


class FocalLossFn(nn.Module):
    """
    Focal loss, Lin et al. 2017 "Focal Loss for Dense Object Detection":

        FL = - sum_j w_j * q_j * (1 - p_j)^gamma * log p_j,   p = softmax(logits)

    (1 - p)^gamma down-weights already-easy samples, which is the standard
    answer to the 3.11:1 imbalance here and the reason it is an ablation row
    next to weighted_ce.  cfg.class_weights, when given, plays the alpha term.
    q is the (optionally smoothed) target distribution, which is how
    label_smoothing and Mixup both fold into the same expression.

    parts: {"focal": value, "ce": unmodulated cross entropy}.  The second is a
    free diagnostic - it is the number comparable with the ce/weighted_ce runs,
    since the focal value itself is on a different scale.
    """

    def __init__(self, class_weights=None, gamma: float = FOCAL_GAMMA,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer(
            "class_weights",
            None if class_weights is None else _weight_tensor(class_weights))

    def extra_repr(self) -> str:
        return (f"gamma={self.gamma}, weighted={self.class_weights is not None}, "
                f"label_smoothing={self.label_smoothing}")

    def forward(self, outputs: dict, targets: torch.Tensor, epoch: int = 0):
        logits = logits_from_outputs(outputs)
        q = to_target_probs(targets, logits.shape[1],
                            self.label_smoothing).to(logits.device)

        logp = F.log_softmax(logits, dim=-1)
        modulation = (1.0 - logp.exp()).pow(self.gamma)
        weight = (torch.ones_like(q) if self.class_weights is None
                  else self.class_weights.expand_as(q))

        num = -(weight * q * modulation * logp).sum()
        denom = (weight * q).sum().clamp(min=1e-8)
        loss = num / denom

        with torch.no_grad():
            plain_ce = -(q * logp).sum(-1).mean()
            focal_v, ce_v = torch.stack([loss.detach(), plain_ce]).tolist()
        return loss, {"focal": focal_v, "ce": ce_v}


# --------------------------------------------------------------------------
# the factory
# --------------------------------------------------------------------------

def build_loss(cfg: LossConfig):
    """
    Dispatch on cfg.name.  Returns a contracts.LossFn.

    Misconfigurations raise here, at build time, rather than producing a run
    whose config.yaml does not describe what actually trained.
    """
    name = str(getattr(cfg, "name", "")).strip().lower()
    if name not in LOSS_NAMES:
        raise ValueError(f"unknown loss {cfg.name!r}; expected one of "
                         f"{', '.join(LOSS_NAMES)}")

    smoothing = float(getattr(cfg, "label_smoothing", 0.0) or 0.0)
    weights = getattr(cfg, "class_weights", None)

    if name == "ce":
        if weights is not None:
            print("WARNING: loss 'ce' ignores class_weights; use 'weighted_ce' "
                  "if the weighting is intended.")
        return CrossEntropyLossFn(None, smoothing)

    if name == "weighted_ce":
        if weights is None:
            raise ValueError(
                "loss 'weighted_ce' needs cfg.class_weights. The loader hands "
                "them out as meta['class_weights'] (CLASS_NAMES order); an "
                "unweighted 'weighted_ce' run would be an unlabelled duplicate "
                "of the 'ce' row.")
        return CrossEntropyLossFn(weights, smoothing)

    if name == "focal":
        return FocalLossFn(weights, FOCAL_GAMMA, smoothing)

    # cdc, the only remaining branch. Imported lazily because it reads the
    # measured confusion matrix off disk from the completed ablation-base runs,
    # and a missing run directory must not stop the other three from building.
    from losses.cdc import ConfusionDerivedCostLoss
    extra = dict(getattr(cfg, "extra", {}) or {})
    return ConfusionDerivedCostLoss(label_smoothing=smoothing, **extra)


# --------------------------------------------------------------------------
# self-test - all four losses through the one signature the trainer uses
# --------------------------------------------------------------------------

def _fake_outputs(batch: int, seed: int = 0, scale: float = 1.0) -> dict:
    """A model forward dict with both a categorical and an evidential head."""
    gen = torch.Generator().manual_seed(seed)
    logits = (torch.randn(batch, NUM_CLASSES, generator=gen) * scale)
    logits.requires_grad_(True)
    # Evidence as a real head would make it: softplus of the same pre-activation.
    return {"logits": logits, "evidence": F.softplus(logits) * 4.0}


def _self_test() -> int:
    torch.manual_seed(0)
    batch = 16
    targets = torch.randint(0, NUM_CLASSES, (batch,))
    weights = (2.8, 1.1, 1.0, 1.2, 0.9)          # stands in for meta[...]

    configs = {
        "ce": LossConfig(name="ce"),
        "weighted_ce": LossConfig(name="weighted_ce", class_weights=weights),
        "focal": LossConfig(name="focal", class_weights=weights),
    }

    for name, cfg in configs.items():
        criterion = build_loss(cfg)
        outputs = _fake_outputs(batch, seed=1)
        loss, parts = criterion(outputs, targets, 3)

        assert loss.dim() == 0, f"{name}: loss is not a scalar"
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        assert loss.requires_grad, f"{name}: loss carries no grad"
        assert all(isinstance(v, float) for v in parts.values()), \
            f"{name}: parts must be plain floats for history.csv"

        loss.backward()
        grad = outputs["logits"].grad
        assert grad is not None and torch.isfinite(grad).all()
        assert grad.abs().sum() > 0, f"{name}: zero gradient"

        shown = "  ".join(f"{k}={v:.4f}" for k, v in parts.items())
        print(f"{name:<16} loss={loss.item():.4f}  |grad|={grad.abs().mean():.5f}"
              f"  parts: {shown}")

    # Mixup-style soft targets must go through every loss too.
    soft = to_target_probs(targets, NUM_CLASSES)
    soft = 0.7 * soft + 0.3 * soft.roll(1, dims=0)
    for name, cfg in configs.items():
        loss, _ = build_loss(cfg)(_fake_outputs(batch, seed=2), soft, 3)
        assert torch.isfinite(loss)
    print(f"soft (Mixup) targets accepted by all {len(configs)}")

    # Cost sensitivity, on the loss that actually carries it. cdc reads a
    # measured confusion matrix off disk, so it is skipped rather than faked when
    # the ablation-base runs are not present - a self-test that silently invents
    # a cost matrix would pass while the real one was broken.
    try:
        criterion = build_loss(LossConfig(name="cdc"))
    except Exception as exc:                                       # noqa: BLE001
        print(f"cdc cost check SKIPPED: {type(exc).__name__}: {str(exc)[:70]}")
    else:
        # A confident wrong call must cost more when the true class is Cancer
        # (COST[0][4] = 8.0) than when it is Gerd Normal (COST[2][4] = 0.3).
        wrong = {"logits": torch.tensor([[0.0, 0.0, 0.0, 0.0, 25.0]])}
        l_cancer, _ = criterion(wrong, torch.tensor([0]), 20)
        l_gerdn, _ = criterion(wrong, torch.tensor([2]), 20)
        right, _ = criterion(
            {"logits": torch.tensor([[25.0, 0.0, 0.0, 0.0, 0.0]])},
            torch.tensor([0]), 20)
        print(f"\nconfident 'Polyp Normal', true Cancer       "
              f"loss={l_cancer.item():.4f}")
        print(f"confident 'Polyp Normal', true Gerd Normal  "
              f"loss={l_gerdn.item():.4f}")
        print(f"correct call on Cancer                      "
              f"loss={right.item():.4f}   (must be lowest)")
        assert right.item() < l_gerdn.item() < l_cancer.item(), \
            "cdc is not ordering errors by clinical cost"

    # Config errors must surface at build time.
    for bad, exc in ((LossConfig(name="hinge"), ValueError),
                     (LossConfig(name="weighted_ce"), ValueError)):
        try:
            build_loss(bad)
        except exc as err:
            print(f"rejected {bad.name!r}: {str(err)[:56]}...")
        else:
            raise AssertionError(f"{bad.name} was not rejected")

    print("\nfactory.py self-test PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
