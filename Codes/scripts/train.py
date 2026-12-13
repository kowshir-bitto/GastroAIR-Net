"""
Stage S3 - the single entrypoint that trains one run.

    python Codes/scripts/train.py --config Codes/configs/proposed/ablate_dap_air.yaml
    python Codes/scripts/train.py --config <cfg> --fold 2 --seed 7
    python Codes/scripts/train.py --config <cfg> --set model.embed_dim=192 --dry-run
    for k in 0 1 2 3 4; do
        python Codes/scripts/train.py --config <cfg> --fold $k || break
    done

The YAML mirrors contracts.RunConfig exactly - three nested sections plus the
top-level run fields.  Unknown keys are an error rather than a shrug, because a
typo'd hyperparameter that is silently ignored produces a run that claims a
setting it never used:

    model:  {name: gastroair, extra: {backbone: swin_tiny, use_air: true}}
    data:   {image_root: raw, batch_size: 32, balance: weighted_sampler}
    loss:   {name: cost_evidential, kl_anneal_epochs: 10}
    fold: 0
    seed: 42
    epochs: 60
    lr: 3.0e-4
    variant: "vim+attn+evid"

Every flag override is applied to the parsed YAML before the config object is
built, so what --dry-run prints is exactly what gets trained and snapshotted
into config.yaml.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contracts import (DataConfig, LossConfig, ModelConfig, N_FOLDS,  # noqa: E402
                       RunConfig)
from engine.trainer import run_training  # noqa: E402

SECTIONS = {"model": ModelConfig, "data": DataConfig, "loss": LossConfig}

# --flag -> (section or None, key). Only the knobs that get swept from the shell.
FLAG_TARGETS = {
    "fold": (None, "fold"),
    "seed": (None, "seed"),
    "epochs": (None, "epochs"),
    "lr": (None, "lr"),
    "weight_decay": (None, "weight_decay"),
    "warmup_epochs": (None, "warmup_epochs"),
    "early_stop_patience": (None, "early_stop_patience"),
    "variant": (None, "variant"),
    "notes": (None, "notes"),
    "model_name": ("model", "name"),
    "pretrained": ("model", "pretrained"),
    "img_size": ("model", "img_size"),
    "image_root": ("data", "image_root"),
    "batch_size": ("data", "batch_size"),
    "num_workers": ("data", "num_workers"),
    "balance": ("data", "balance"),
    "augment": ("data", "augment"),
    "loss_name": ("loss", "name"),
}


def _as_bool(raw):
    text = str(raw).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"error: cannot read {raw!r} as a boolean")


def _coerce(dc, key, raw):
    """
    Cast a --set string to the field's type.

    The dataclass default carries the type at runtime; contracts.py uses
    `from __future__ import annotations` so field.type is only a string, and the
    default is the more reliable of the two.  Fields without a default (fold)
    fall back to the annotation text.
    """
    if not isinstance(raw, str):
        return raw
    field = {f.name: f for f in dataclasses.fields(dc)}.get(key)
    if field is None:
        raise SystemExit(f"error: {dc.__name__} has no field {key!r}")
    default = field.default
    hint = default if default is not dataclasses.MISSING else None
    if isinstance(hint, bool) or (hint is None and "bool" in str(field.type)):
        return _as_bool(raw)
    if isinstance(hint, int) and not isinstance(hint, bool):
        return int(raw)
    if isinstance(hint, float):
        return float(raw)
    if isinstance(hint, str):
        return raw
    if hint is None:
        text = str(field.type)
        if text.startswith("int"):
            return int(raw)
        if text.startswith("float"):
            return float(raw)
    return yaml.safe_load(raw)


def _apply(doc, section, key, value):
    if section is None:
        doc[key] = value
    else:
        doc.setdefault(section, {})[key] = value


def _build_config(doc) -> RunConfig:
    doc = dict(doc)
    kwargs = {}
    for name, dc in SECTIONS.items():
        values = dict(doc.pop(name, {}) or {})
        known = {f.name for f in dataclasses.fields(dc)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise SystemExit(f"error: unknown {name} keys {unknown}; "
                             f"{dc.__name__} accepts {sorted(known)}")
        # YAML has no tuple, but the contract's frozen dataclasses need hashable
        # fields.
        for key, value in list(values.items()):
            if isinstance(value, list):
                values[key] = tuple(value)
        kwargs[name] = dc(**values)

    known = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = sorted(set(doc) - known)
    if unknown:
        raise SystemExit(f"error: unknown top-level keys {unknown}; "
                         f"RunConfig accepts {sorted(known - set(SECTIONS))}")
    kwargs.update(doc)
    if "fold" not in kwargs:
        raise SystemExit("error: no fold given, in the YAML or via --fold")
    cfg = RunConfig(**kwargs)
    if not 0 <= cfg.fold < N_FOLDS:
        raise SystemExit(f"error: fold {cfg.fold} outside 0..{N_FOLDS - 1}")
    return cfg


def as_dict(cfg: RunConfig) -> dict:
    return dataclasses.asdict(cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight-decay", type=float)
    ap.add_argument("--warmup-epochs", type=int)
    ap.add_argument("--early-stop-patience", type=int)
    ap.add_argument("--variant")
    ap.add_argument("--notes")
    ap.add_argument("--model-name", help="overrides model.name, and so run_id")
    ap.add_argument("--pretrained", type=_as_bool)
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--image-root", choices=("raw", "clahe"))
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--balance", choices=("none", "weighted_sampler", "class_weights"))
    ap.add_argument("--augment", choices=("none", "standard", "strong"))
    ap.add_argument("--loss-name")
    amp = ap.add_mutually_exclusive_group()
    amp.add_argument("--amp", dest="amp", action="store_true", default=None)
    amp.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="[section.]key=value",
                    help="any other field, e.g. --set model.drop_path=0.2 "
                         "--set loss.kl_weight=0.5. Repeatable.")
    ap.add_argument("--dry-run", action="store_true",
                    help="resolve and print the config, train nothing")
    args = ap.parse_args()

    if not args.config.is_file():
        print(f"error: no such config {args.config}", file=sys.stderr)
        return 1
    with open(args.config) as fh:
        doc = yaml.safe_load(fh) or {}
    if not isinstance(doc, dict):
        print(f"error: {args.config} must contain a mapping", file=sys.stderr)
        return 1

    for flag, (section, key) in FLAG_TARGETS.items():
        value = getattr(args, flag, None)
        if value is not None:
            _apply(doc, section, key, value)
    if args.amp is not None:
        doc["amp"] = args.amp

    for override in args.overrides:
        if "=" not in override:
            print(f"error: --set expects key=value, got {override!r}",
                  file=sys.stderr)
            return 1
        path, raw = override.split("=", 1)
        path = path.strip()
        if "." in path:
            section, key = path.split(".", 1)
            if section not in SECTIONS:
                print(f"error: --set section must be one of "
                      f"{sorted(SECTIONS)}, got {section!r}", file=sys.stderr)
                return 1
            _apply(doc, section, key, _coerce(SECTIONS[section], key, raw))
        else:
            _apply(doc, None, path, _coerce(RunConfig, path, raw))

    cfg = _build_config(doc)
    print(f"config    {args.config}")
    print(f"run_id    {cfg.run_id}")
    print(yaml.safe_dump(as_dict(cfg), sort_keys=False, default_flow_style=False),
          end="")

    if args.dry_run:
        print("--dry-run: nothing trained")
        return 0

    result = run_training(cfg)
    print(json.dumps({"run_id": result["run_id"],
                      "artifact_dir": result["artifact_dir"],
                      "best_epoch": result["best_epoch"],
                      "best_val_macro_f1": result["best_val_macro_f1"],
                      "test_macro_f1": result["metrics"].get("macro_f1"),
                      "test_accuracy": result["metrics"].get("accuracy")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
