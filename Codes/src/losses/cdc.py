"""
CDC - Confusion-Derived Cost, component 3 of GastroAIR-Net.

WHY THE HAND-WRITTEN COST MATRIX FAILED. contracts.COST_MATRIX was written from
clinical severity alone and put its heaviest weight (8.0) on Cancer -> Gerd Normal.
Measured over 4,598 pooled predictions from the five swin_tiny folds, that
confusion happens **0.5 %** of the time. Meanwhile the two dominant error modes got
2.5 and 3.0:

    true -> predicted            rate     hand-written cost
    Gerd        -> Gerd Normal   16.0 %   2.5
    Polyp       -> Polyp Normal  14.6 %   3.0
    Gerd Normal -> Gerd          11.6 %   1.5
    Polyp Normal-> Polyp          6.4 %   1.5
    Cancer      -> Gerd Normal    0.5 %   8.0   <- the heaviest weight, on the rarest error

The weight was almost perfectly anti-correlated with where errors actually occur,
which is why the cost-sensitive loss raised expected clinical cost by 17 % instead
of lowering it: it spent capacity defending a boundary that was never crossed.

TWO THINGS THIS FIXES, AND WHY IT IS NOT JUST METRIC-CHASING.
The dominant errors are **disease -> normal**: Gerd read as Gerd Normal, Polyp read
as Polyp Normal. Those are false negatives - a missed lesion - which is the error a
clinician cares most about after a missed cancer. So weighting by measured confusion
happens to also weight by clinical harm, and the two motivations agree rather than
compete. `fn_boost` makes that explicit instead of leaving it to coincidence.

Cancer keeps real weight through the `alpha` blend with the clinical matrix, so the
loss cannot decide cancer is cheap just because the model already handles it well.
That distinction matters: measured confusion says where the model is weak *today*,
clinical severity says what must never be got wrong. The blend keeps both.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import CLASS_NAMES, COST_MATRIX, NUM_CLASSES, RUNS_DIR  # noqa: E402

# Classes that are the "normal" counterpart of a disease class. Used to identify
# false negatives, which is a clinical judgement and so is stated explicitly here
# rather than inferred from the label strings.
NORMAL_CLASSES = ("Gerd Normal", "Polyp Normal")
NORMAL_IDX = tuple(CLASS_NAMES.index(c) for c in NORMAL_CLASSES)
DISEASE_IDX = tuple(i for i in range(NUM_CLASSES) if i not in NORMAL_IDX)


def measured_confusion(variant: str = "swin_tiny", runs_dir=RUNS_DIR) -> np.ndarray:
    """
    Row-normalised confusion matrix pooled over every fold of `variant`.

    Pooled rather than averaged per fold so each image contributes once, and read
    from the stored probs.npy so this never needs a model in memory. Uses the
    ABLATION BASE, not the proposed model: deriving the cost from the proposed
    model's own errors would be circular.
    """
    from sklearn.metrics import confusion_matrix
    probs, labels = [], []
    for d in sorted(Path(runs_dir).glob(f"*__{variant}__*")):
        if (d / "probs.npy").exists() and (d / "labels.npy").exists():
            probs.append(np.load(d / "probs.npy"))
            labels.append(np.load(d / "labels.npy"))
    if not probs:
        raise FileNotFoundError(
            f"no completed runs for variant '{variant}' under {runs_dir}. "
            "CDC needs a measured confusion matrix; train the ablation base first.")
    p = np.concatenate(probs)
    l = np.concatenate(labels)
    return confusion_matrix(l, p.argmax(1), labels=list(range(NUM_CLASSES)),
                            normalize="true").astype(np.float64)


def build_cost_matrix(alpha: float = 0.5, fn_boost: float = 1.5,
                      variant: str = "swin_tiny", runs_dir=RUNS_DIR,
                      save_to: Path | None = None) -> np.ndarray:
    """
    C = alpha * S_clinical + (1 - alpha) * M_measured, then false negatives boosted.

    Both terms are scaled to off-diagonal mean 1 before blending, so `alpha` is a
    genuine mixing weight and not an accident of the two matrices' units. The
    diagonal is zero: a correct prediction is never penalised.

    alpha = 1 recovers the clinical matrix (the configuration already measured to
    fail), alpha = 0 is purely data-driven. Ablatable as a single scalar.
    """
    S = np.asarray(COST_MATRIX, dtype=np.float64).copy()
    M = measured_confusion(variant, runs_dir).copy()
    np.fill_diagonal(S, 0.0)
    np.fill_diagonal(M, 0.0)

    def unit_offdiag(A):
        m = A[A > 0].mean() if (A > 0).any() else 1.0
        return A / max(m, 1e-12)

    C = alpha * unit_offdiag(S) + (1.0 - alpha) * unit_offdiag(M)

    # Disease predicted as its normal counterpart is a missed lesion. Boosting it
    # is a clinical statement, not a fit to the data - keep it separate from the
    # blend so a reviewer can see which part is which.
    for i in DISEASE_IDX:
        for j in NORMAL_IDX:
            C[i, j] *= fn_boost
    np.fill_diagonal(C, 0.0)

    if save_to is not None:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        with open(save_to, "w") as fh:
            json.dump({"alpha": alpha, "fn_boost": fn_boost,
                       "source_variant": variant,
                       "class_names": list(CLASS_NAMES),
                       "clinical_matrix": S.tolist(),
                       "measured_confusion": M.tolist(),
                       "cost_matrix": C.tolist()}, fh, indent=2)
    return C


class ConfusionDerivedCostLoss(nn.Module):
    """
    Cost-weighted cross-entropy plus a margin on the confusable pairs.

    Satisfies contracts.LossFn: __call__(outputs, targets, epoch) -> (loss, parts).

    Term 1 - cost-weighted CE. Each sample's cross-entropy is scaled by how
    expensive its *most likely* mistake is, so hard-and-expensive samples dominate
    the gradient. Weighting by the predicted-class cost rather than a per-class
    constant is what makes this different from weighted CE, which cannot express
    "confusing A with B is worse than confusing A with C".

    Term 2 - pairwise margin. For pairs whose measured confusion exceeds
    `pair_threshold`, require the true class's logit to exceed the confusable
    class's by at least `margin`. Implemented as a hinge, so it contributes exactly
    zero once the gap is achieved and cannot distort pairs that are already
    separable - which is the failure the class-attention block made when it applied
    capacity everywhere.
    """

    def __init__(self, cost_matrix=None, alpha: float = 0.5,
                 fn_boost: float = 1.5, cost_weight: float = 1.0,
                 margin: float = 1.0, margin_weight: float = 0.2,
                 pair_threshold: float = 0.08, label_smoothing: float = 0.0,
                 variant: str = "swin_tiny"):
        super().__init__()
        C = (np.asarray(cost_matrix, dtype=np.float64) if cost_matrix is not None
             else build_cost_matrix(alpha, fn_boost, variant))
        self.register_buffer("cost", torch.tensor(C, dtype=torch.float32))

        M = measured_confusion(variant)
        np.fill_diagonal(M, 0.0)
        pairs = [(i, j) for i in range(NUM_CLASSES) for j in range(NUM_CLASSES)
                 if i != j and M[i, j] >= pair_threshold]
        self.pairs = pairs
        self.register_buffer(
            "pair_idx",
            torch.tensor(pairs, dtype=torch.long) if pairs
            else torch.zeros((0, 2), dtype=torch.long))

        self.cost_weight = float(cost_weight)
        self.margin = float(margin)
        self.margin_weight = float(margin_weight)
        self.label_smoothing = float(label_smoothing)

        names = [f"{CLASS_NAMES[i]}->{CLASS_NAMES[j]} ({M[i, j]*100:.1f}%)"
                 for i, j in pairs]
        print(f"  CDC: alpha={alpha} fn_boost={fn_boost} "
              f"margin={margin}x{margin_weight}")
        print(f"  CDC: {len(pairs)} confusable pair(s) above "
              f"{pair_threshold:.0%}: {names if names else 'none'}")

    def forward(self, outputs: dict, targets: torch.Tensor, epoch: int = 0):
        logits = outputs["logits"].float()
        n = logits.shape[0]
        ar = torch.arange(n, device=logits.device)

        ce = F.cross_entropy(logits, targets, reduction="none",
                             label_smoothing=self.label_smoothing)
        # Cost of the mistake this sample is closest to making. Detached: the
        # weight selects which samples matter, it is not itself optimised - a
        # gradient through argmax would be meaningless anyway.
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            w = 1.0 + self.cost_weight * self.cost[targets, pred]
        cost_ce = (w * ce).mean()

        parts = {"ce": float(ce.mean().item()),
                 "cost_ce": float(cost_ce.item()),
                 "mean_cost_w": float(w.mean().item())}
        loss = cost_ce

        if len(self.pairs) and self.margin_weight > 0:
            hinge = logits.new_zeros(())
            count = 0
            for k in range(self.pair_idx.shape[0]):
                i, j = int(self.pair_idx[k, 0]), int(self.pair_idx[k, 1])
                m = targets == i
                if not m.any():
                    continue
                gap = logits[m, i] - logits[m, j]
                hinge = hinge + F.relu(self.margin - gap).mean()
                count += 1
            if count:
                margin_term = self.margin_weight * hinge / count
                loss = loss + margin_term
                parts["margin"] = float(margin_term.item())
        return loss, parts


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    short = [c[:4] for c in CLASS_NAMES]

    for a in (1.0, 0.5, 0.0):
        C = build_cost_matrix(alpha=a)
        print(f"\n--- alpha={a} "
              f"({'clinical only' if a == 1 else 'measured only' if a == 0 else 'blend'})")
        print("        " + "".join(f"{s:>7}" for s in short))
        for i, s in enumerate(short):
            print(f"  {s:<6}" + "".join(f"{C[i, j]:>7.2f}" for j in range(NUM_CLASSES)))

    out = Path("Outputs/tables/cdc_cost_matrix.json")
    build_cost_matrix(alpha=0.5, save_to=out)
    print(f"\nwrote {out}")

    fn = ConfusionDerivedCostLoss(alpha=0.5)
    logits = torch.randn(16, NUM_CLASSES, requires_grad=True)
    targets = torch.randint(0, NUM_CLASSES, (16,))
    loss, parts = fn({"logits": logits}, targets, 0)
    loss.backward()
    print(f"loss {loss.item():.4f}  parts {parts}")
    assert torch.isfinite(loss) and logits.grad is not None
    print("gradient OK")
