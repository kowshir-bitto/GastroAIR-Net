"""
The one place a model is ever constructed.

    from models.factory import build_model
    model = build_model(ModelConfig(name="swin_tiny", pretrained=True))

Every trainer, evaluator and figure script goes through build_model, so a model
name means exactly one architecture everywhere in the paper and T4/T5/T8 rows
can never disagree about what "vit_small" was.

Dispatch covers two families:

    the five timm baselines + linear_probe_quality   -> models/baselines.py
    gastroair (the proposed model and its ablations) -> models/gastroair.py

Earlier drafts also dispatched Vision Mamba (vim_tiny/vim_small), UC-ViMNet and
UC-SwinNet. Those branches were abandoned and their modules deleted; no result in
the paper comes from them. The lazy-import machinery is kept because gastroair
still uses it, and because it is what stops a broken optional dependency in one
family from preventing the baselines from building.

Run this file directly for the build-and-shapes smoke test:

    python Codes/src/models/factory.py --img-size 224 --batch 2
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import inspect
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:                 # runnable from the project root
    sys.path.insert(0, str(_SRC))

import torch
import torch.nn as nn

from contracts import NUM_CLASSES, ModelConfig
from models.baselines import BASELINE_NAMES, build_baseline

# The proposed model. One class covers every rung of the ablation ladder - dap,
# air, cdc and dap_air are the same architecture under different cfg.extra flags,
# which is why the run_id has to carry the variant (see contracts.RunConfig).
GASTROAIR_NAMES = ("gastroair",)

MODEL_NAMES: tuple[str, ...] = BASELINE_NAMES + GASTROAIR_NAMES

# The builder's name is not fixed by the contract, only its signature is, so try
# the plausible spellings in order and say clearly what was looked for if none is
# present.
_GASTROAIR_ENTRYPOINTS = ("gastroair", "build_gastroair", "GastroAIRNet")


def _build_from_sibling(stem: str, entrypoints: tuple[str, ...],
                        cfg: ModelConfig) -> nn.Module:
    """Import Codes/src/models/<stem>.py and call the first builder it exposes."""
    try:
        mod = importlib.import_module(f"models.{stem}")
    except ImportError as exc:
        raise ImportError(
            f"model {cfg.name!r} needs Codes/src/models/{stem}.py, which could "
            f"not be imported ({exc}). The baselines in models/baselines.py do "
            f"not depend on it and still build."
        ) from exc

    for attr in entrypoints:
        fn = getattr(mod, attr, None)
        # `fn is build_model` guards the one real hazard in the candidate list:
        # a sibling that re-exports this function would otherwise recurse until
        # the stack dies.
        if not callable(fn) or fn is build_model:
            continue
        params = inspect.signature(fn).parameters
        if any(p.kind is not p.KEYWORD_ONLY for p in params.values()):
            return fn(cfg)
        # A keyword-only builder gets the config spread across its keywords.
        return fn(**{k: v for k, v in dataclasses.asdict(cfg).items()
                     if k in params})

    raise AttributeError(
        f"models/{stem}.py defines none of {entrypoints}; cannot build "
        f"{cfg.name!r}. Add one that takes a ModelConfig and returns nn.Module."
    )


def build_model(cfg: ModelConfig) -> nn.Module:
    """Build the model named by cfg.name.  The only constructor anyone calls."""
    if cfg.name in BASELINE_NAMES:
        return build_baseline(cfg)
    if cfg.name in GASTROAIR_NAMES:
        return _build_from_sibling("gastroair", _GASTROAIR_ENTRYPOINTS, cfg)
    raise ValueError(f"unknown model name {cfg.name!r}. Available: "
                     + ", ".join(MODEL_NAMES))


def count_params_m(model: nn.Module) -> float:
    """Parameter count in millions for the T8 column.  Buffers are excluded,
    which is the convention every published parameter count follows."""
    return sum(p.numel() for p in model.parameters()) / 1e6


# --------------------------------------------------------------------------
# smoke test
# --------------------------------------------------------------------------

def _check(cfg: ModelConfig, batch: int, device: str) -> dict:
    """Build, forward, backward once; report shapes and parameter count."""
    model = build_model(cfg).to(device)
    model.train()
    x = torch.randn(batch, 3, cfg.img_size, cfg.img_size, device=device)
    out = model(x)

    if not isinstance(out, dict) or "logits" not in out:
        raise TypeError(f"{cfg.name}: forward must return a dict with 'logits', "
                        f"got {type(out).__name__}")
    logits = out["logits"]
    if tuple(logits.shape) != (batch, cfg.num_classes):
        raise ValueError(f"{cfg.name}: logits {tuple(logits.shape)} != "
                         f"{(batch, cfg.num_classes)}")

    targets = torch.randint(0, cfg.num_classes, (batch,), device=device)
    nn.functional.cross_entropy(logits, targets).backward()
    n_grad = sum(1 for p in model.parameters()
                 if p.requires_grad and p.grad is not None)

    feats = out.get("features")
    return {
        "name": cfg.name,
        "keys": ",".join(sorted(out)),
        "logits": str(tuple(logits.shape)),
        "features": "-" if feats is None else str(feats.shape[-1]),
        "params_m": count_params_m(model),
        "backward": f"{n_grad} grads",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="cpu",
                    help="cpu keeps the smoke test independent of the GPU state")
    ap.add_argument("--models", nargs="+", default=None,
                    help=f"default: the baselines. all of: {' '.join(MODEL_NAMES)}")
    ap.add_argument("--pretrained", action="store_true",
                    help="off by default so the test needs no network access")
    args = ap.parse_args()

    names = args.models or list(BASELINE_NAMES)
    rows, failures = [], []
    for name in names:
        cfg = ModelConfig(name=name, img_size=args.img_size,
                          num_classes=NUM_CLASSES, pretrained=args.pretrained)
        try:
            rows.append(_check(cfg, args.batch, args.device))
        except Exception as exc:                                   # noqa: BLE001
            failures.append((name, f"{type(exc).__name__}: {exc}"))

    head = ("model", "forward keys", "logits", "feat dim", "params (M)", "backward")
    print(f"\n{head[0]:<22}{head[1]:<38}{head[2]:<12}{head[3]:>9}"
          f"{head[4]:>13}{head[5]:>14}")
    print("-" * 108)
    for r in rows:
        print(f"{r['name']:<22}{r['keys']:<38}{r['logits']:<12}"
              f"{r['features']:>9}{r['params_m']:>13.3f}{r['backward']:>14}")
    print("-" * 108)
    print(f"{len(rows)}/{len(names)} built, forwarded and backwarded at "
          f"{args.batch}x3x{args.img_size}x{args.img_size}")

    for name, err in failures:
        print(f"  FAILED {name}: {err}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
