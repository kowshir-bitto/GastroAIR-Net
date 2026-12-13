"""
Stage S10 - one trained GastroPath checkpoint, one external dataset, two
protocols that answer two different questions.

    ZERO-SHOT   load the checkpoint, evaluate on the mapped external labels,
                train nothing. This is the generalisation claim and the only one
                of the two that is.
    FINE-TUNE   continue training the same checkpoint on the external TRAIN
                split and score the external TEST split. This measures how well
                the representation adapts. Presenting a fine-tuned number as
                external validation is the easiest way in this whole project to
                overstate a result, so the protocol is part of the variant name,
                the registry note and metrics.json, not just of this docstring.

Both protocols write a normal Outputs/runs/<run_id>/ through
engine.run_writer.RunWriter, so an external run carries the same artifact
contract as a GastroPath run and appears in registry.csv. They are told apart by
dataset= ("gastrovision", never "gastropath") and by the protocol in the variant:

    gastroair__dap_air_zeroshot__gastrovision__f0__s42
    gastroair__dap_air_finetune50__gastrovision__f0__s42

NOTHING ABOUT THE EXTERNAL DATA IS DEFINED HERE. Codes/src/data/external.py owns
the label mapping, the exclusions and their reasons, root resolution, the
manifests, the grouped splits, the pad-to-square geometry and the dataset
caveats. This script imports all of it. A second copy of that mapping living in
an eval script is exactly the inconsistency a reviewer finds first, so the only
mapping facts this file states are pointers - label_mapping_json and
mapping_table_csv - written into every run it produces.

WHEN THE EXTERNAL LABEL SPACE IS SMALLER THAN FIVE. An external set whose folders
do not cover all five classes leaves some unscoreable. The model still emits 5 columns
and compute_all still averages f1 over all 5 - which charges the model a zero for
a class that cannot be scored and drags macro-F1 down by a fifth. The registry
keeps that all-five number, because it is what compute_all produced and nothing
here overrides a computed metric; metrics.json additionally carries
`macro_f1_present`, `balanced_accuracy_present` and friends, which are means of
compute_all's OWN per-class entries over the classes that can occur, plus
`classes_absent` naming them and `frac_predicted_absent_class` counting how often
the model reached for a class that does not exist. Nothing is recomputed; only
the set being averaged over changes, and it is stated. `--restrict-labels` is the
other reading - zero the impossible columns and renormalise, i.e. forced choice
among the classes that exist - and it tags the variant `_restricted` so the two
readings can never share a run id.

LEAKAGE, WHICH DECIDES WHICH NUMBER MEANS WHAT. DAP pretraining used HyperKvasir
(Outputs/dap/swin_tiny_hyperkvasir.pt), whose source is Baerum Hospital. One of
GastroVision's two centres is also Baerum, and no image-level overlap check has
been run, so "external" here means "not a dataset known to contain the
pretraining images", not "unseen centre". data.external.DATASET_NOTES carries the
full text and every run written here copies it into metrics.json.

    python Codes/scripts/eval_external.py --dataset gastrovision --protocol zeroshot
    python Codes/scripts/eval_external.py --dataset gastrovision --protocol both --all-folds
    python Codes/scripts/eval_external.py --dataset gastrovision --protocol finetune --epochs 50
    python Codes/scripts/eval_external.py --dataset gastrovision --limit 12 --dry-run

--limit subsamples the manifest to N images per GastroPath class. It exists for
smoke tests: any run made with it is smoke_test=true in metrics.json and carries
"SMOKE TEST" in its registry note, and it is not a result.

Side artifact, merged idempotently, one row per run:
    Outputs/tables/external_eval_summary.csv
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import data.external as ext                                        # noqa: E402
from analysis.metrics import compute_all                           # noqa: E402
from contracts import (CLASS_NAMES, COST_MATRIX, N_FOLDS,          # noqa: E402
                       NUM_CLASSES, PROJECT_ROOT, RUNS_DIR, DataConfig,
                       LossConfig, ModelConfig, RunConfig)
from data.dataset import class_counts, inverse_frequency_weights   # noqa: E402
from engine.run_writer import RunWriter                            # noqa: E402
# _param_groups and _cosine_with_warmup are private by name only. Importing them
# is deliberate: the fine-tune loop below must use the same parameter grouping
# and the same warmup+cosine schedule as engine/trainer.py, or a fine-tune number
# differs from a GastroPath number for reasons that have nothing to do with data.
from engine.trainer import (_cosine_with_warmup, _param_groups,    # noqa: E402
                            evaluate, measure_efficiency, seed_everything)
from losses.factory import build_loss                              # noqa: E402
from models.factory import build_model                             # noqa: E402

PROTOCOLS = ("zeroshot", "finetune", "both")
TABLES_DIR = PROJECT_ROOT / "Outputs" / "tables"
SUMMARY_CSV = TABLES_DIR / "external_eval_summary.csv"

PROTOCOL_MEANING = {
    "zeroshot": "GENERALISATION. The checkpoint was evaluated unchanged on the "
                "mapped external labels; no external image was ever trained on. "
                "This is the number that supports a cross-dataset claim.",
    "finetune": "ADAPTATION, NOT GENERALISATION. The checkpoint was further "
                "trained on an external train split and scored on a disjoint "
                "external test split, so it has seen this dataset's "
                "distribution. It must never be quoted as external validation.",
}

# data.external's own caveat, repeated into every fine-tune artifact because it
# is the one most likely to be dropped between here and the manuscript.
FINETUNE_SPLIT_LIMITATION = (
    "The external splits are grouped on EXACT-duplicate pixels only "
    "(data.external.build_external_splits). GastroPath uses DINOv2 pseudo-groups "
    "at cosine d=0.15 (PLAN.md 3.2); that threshold was calibrated on GastroPath "
    "and deliberately not transferred to a different centre, scope and colour "
    "pipeline. Two frames of one lesion seconds apart therefore land in "
    "different splits, so the fine-tune score is an OPTIMISTIC estimate. The "
    "zero-shot score, which trains on nothing, is unaffected.")

AIR_NOTE = (
    "The AIR auxiliary loss is not added to the objective here, matching "
    "engine/trainer.py, which does not consume outputs['air_loss'] either. This "
    "loop reproduces the trainer that produced the source checkpoint rather than "
    "inventing a different recipe for the external set.")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def index_fingerprint(relpaths) -> str:
    """
    sha1 over the ordered image list.

    A zero-shot run and a fine-tune run are comparable only if they were built
    from the same mapping, the same manifest and the same --limit. This is the
    one string that lets a reader check that rather than assume it.
    """
    blob = "\n".join(str(r) for r in relpaths).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def subsample(frame, limit, seed):
    """
    At most `limit` rows per GastroPath class, drawn with a fixed seed.

    Per PAPER class rather than per external folder, so a smoke subsample keeps
    the class balance the full run would have instead of over-representing
    whichever class has three source folders. Sampled rather than head()-ed
    because the manifest is ordered by folder: head() would take a Polyp
    subsample entirely from Colon polyps and never touch Gastric polyps. Row
    order is restored to manifest order afterwards, so `indices` still means
    what data.external.ExternalDataset says it means.
    """
    if not limit:
        return frame.reset_index(drop=True)
    rng = np.random.default_rng(int(seed))
    keep = []
    for k in range(NUM_CLASSES):
        rows = np.flatnonzero(frame["label"].to_numpy() == k)
        if rows.size == 0:
            continue
        if rows.size > int(limit):
            rows = rows[rng.choice(rows.size, size=int(limit), replace=False)]
        keep.extend(rows.tolist())
    return frame.iloc[sorted(keep)].reset_index(drop=True)


def load_frames(args):
    """
    (eval_frame, split_frame_or_None) for the requested dataset.

    The manifest and the grouped splits are data.external's artifacts, built once
    by Codes/scripts/build_external_manifests.py and read here. --limit
    subsamples what was read; it never writes a truncated manifest over the full
    one, which data.external.build_manifest warns about explicitly.
    """
    manifest = ext.read_manifest(args.dataset)
    splits = None
    path = ext.splits_path(args.dataset)
    if path.exists():
        sp = pd.read_csv(path)
        splits = manifest.merge(sp[["relpath", "split"]], on="relpath",
                                how="left", validate="one_to_one")
        if splits["split"].isna().any():
            raise SystemExit(
                f"error: {int(splits['split'].isna().sum())} manifest row(s) have "
                f"no split in {ext.rel_path(path)}. The two artifacts disagree; "
                "rebuild both with Codes/scripts/build_external_manifests.py.")
    return subsample(manifest, args.limit, args.split_seed), splits


def present_absent(labels):
    present = [k for k in range(NUM_CLASSES) if int((labels == k).sum())]
    return present, [k for k in range(NUM_CLASSES) if k not in present]


# --------------------------------------------------------------------------
# the source run: model rebuilt from its own frozen config
# --------------------------------------------------------------------------

def resolve_source(args, fold):
    """
    (run_dir, checkpoint_path) from either --checkpoint or --variant/--fold.

    A checkpoint alone is not enough to rebuild the model, so a bare --checkpoint
    must still sit inside its run directory next to the config.yaml that produced
    it. Inferring an architecture from a state dict is how a "dap_air" row ends
    up silently being a plain swin_tiny.
    """
    if args.checkpoint:
        ckpt = Path(args.checkpoint).expanduser()
        if not ckpt.is_absolute():
            ckpt = (PROJECT_ROOT / ckpt).resolve()
        if not ckpt.is_file():
            raise SystemExit(f"error: no checkpoint at {ckpt}")
        if not (ckpt.parent / "config.yaml").exists():
            raise SystemExit(
                f"error: {ckpt} has no config.yaml beside it. The model is "
                "rebuilt from the run's frozen config, so the checkpoint must "
                "stay inside its Outputs/runs/<run_id>/ directory.")
        return ckpt.parent, ckpt

    run_id = f"{args.model}__{args.variant}__gastropath__f{fold}__s{args.seed}"
    ckpt = RUNS_DIR / run_id / "checkpoint.pt"
    if not ckpt.is_file():
        available = sorted(p.name for p in
                           RUNS_DIR.glob(f"{args.model}__{args.variant}__*"))
        raise SystemExit(f"error: no checkpoint at {ext.rel_path(ckpt)}. "
                         f"Runs matching {args.model}/{args.variant}: {available}")
    return ckpt.parent, ckpt


def source_fold(run_dir, fallback):
    """
    The fold the source run was trained on, taken from its run id.

    With --checkpoint the fold is whatever that run was, not whatever --fold
    said; a run id claiming f0 for a fold-3 checkpoint would be a lie nothing
    downstream could detect.
    """
    stamped = [p for p in run_dir.name.split("__")
               if p.startswith("f") and p[1:].isdigit()]
    return int(stamped[-1][1:]) if stamped else int(fallback)


def load_source_model(run_dir, ckpt, device):
    """
    Rebuild the architecture from the run's frozen config and load its weights.

    Two things trip this up, and both are handled exactly the way viz/xai.py
    handles them so the two scripts cannot disagree about what "the dap_air
    fold-0 model" is:

      * `dap_checkpoint` in cfg.extra is a RELATIVE path to the HyperKvasir DAP
        weights. Those weights are already inside checkpoint.pt, so re-loading
        them would be redundant and would fail whenever the process was not
        started from the project root. It is popped.
      * AIR's auxiliary head is training-only. It is in the checkpoint and, with
        use_air still true in the config, in the rebuilt model too, so it loads
        cleanly - but it contributes nothing at eval, and a leftover
        air_*/quality key is expected rather than a warning.
    """
    import dataclasses
    import yaml
    cfg_d = yaml.safe_load((run_dir / "config.yaml").read_text())
    m = dict(cfg_d["model"])

    # Carry EVERY ModelConfig field the config recorded, not a hand-picked subset.
    # Picking a subset silently rebuilds a different architecture: swin_tiny was
    # trained with use_class_attention=False and use_evidential_head=False, but a
    # rebuild that dropped those flags fell back to the dataclass defaults (both
    # True), added 15 modules the checkpoint has no weights for, left them
    # randomly initialised, and produced AUC 0.5000 on every class - a broken
    # model reported as a result. Whatever the config says is what gets built.
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    kwargs = {k: v for k, v in m.items() if k in fields and k != "extra"}
    kwargs["pretrained"] = False               # weights come from the checkpoint
    kwargs["extra"] = dict(m.get("extra") or {})
    model_cfg = ModelConfig(**kwargs)
    model_cfg.extra.pop("dap_checkpoint", None)

    model = build_model(model_cfg)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd.get("state_dict", sd))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in unexpected if not k.startswith(("air_", "quality"))]
    print(f"  checkpoint: {len(missing)} missing, {len(unexpected)} unexpected "
          f"key(s) (AIR head excluded)")
    for key in list(missing)[:5] + list(unexpected)[:5]:
        print(f"    {key}")
    # A missing key means a real weight was never loaded, so the layer is random.
    # Refuse rather than score it: this exact situation produced AUC 0.5 across
    # every class and would otherwise have entered the results table.
    if missing:
        raise RuntimeError(
            f"{len(missing)} weight(s) missing from {ckpt.name} - the rebuilt "
            f"architecture does not match the checkpoint, so part of the model "
            f"is randomly initialised. First: {list(missing)[:3]}. Fix the "
            f"config->ModelConfig reconstruction rather than scoring this.")
    return model.to(device), model_cfg, cfg_d


# --------------------------------------------------------------------------
# loaders, both through data.external
# --------------------------------------------------------------------------

def eval_loader(args, frame, img_size):
    """
    (loader, meta) for a frame of manifest rows.

    build_external_loader is shuffle=False and augment="none" by construction and
    returns the coverage, the dataset caveats and the exact preprocessing
    description - which is what the run artifact has to record. It yields the
    (images, labels, indices) contract, so engine.trainer.evaluate consumes it
    unchanged.
    """
    return ext.build_external_loader(
        args.dataset, split=None, manifest=frame, img_size=img_size,
        batch_size=args.batch_size, num_workers=args.num_workers,
        augment="none", geometry=args.geometry)


def train_loader(args, frame, img_size):
    """
    The one loader that must shuffle and may augment, so it is built from
    data.external.ExternalDataset directly rather than through
    build_external_loader, which is deliberately shuffle=False.
    """
    ds = ext.ExternalDataset(frame, ext.resolve_root(args.dataset),
                             img_size=img_size, augment=args.augment,
                             geometry=args.geometry)
    return DataLoader(ds, batch_size=int(args.batch_size), shuffle=True,
                      drop_last=len(ds) >= 2 * int(args.batch_size),
                      num_workers=max(0, int(args.num_workers)),
                      pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------
# the smaller-label-space problem
# --------------------------------------------------------------------------

def restricted_summary(metrics, probs, present, absent, dataset):
    """
    Macro averages over the classes that CAN occur, plus the diagnostics that
    stop an absent class from being invisible.

    Nothing is recomputed. compute_all already produced precision_k, recall_k,
    f1_k and auc_k; this only chooses which k to average over, and says so. The
    all-five macro compute_all returned stays untouched in the registry - it is a
    real number, it is just the wrong one to quote when a fifth of the label
    space cannot appear.

    frac_predicted_absent_class is the counterweight. Under the default protocol
    the model makes a free 5-way choice and may assign an image to a class this
    dataset cannot contain. Those are errors and they are already counted - such
    a prediction lowers the recall of the image's true class - but the rate
    deserves its own number rather than being inferred.
    """
    pred = np.asarray(probs).argmax(axis=1)
    n_absent_pred = int(np.isin(pred, absent).sum()) if absent else 0

    def mean_over(prefix, ks):
        vals = [float(metrics[f"{prefix}_{k}"]) for k in ks
                if np.isfinite(metrics.get(f"{prefix}_{k}", np.nan))]
        return float(np.mean(vals)) if vals else float("nan")

    out = {
        "classes_present": [CLASS_NAMES[k] for k in present],
        "classes_absent": [CLASS_NAMES[k] for k in absent],
        "n_classes_present": len(present),
        "macro_precision_present": mean_over("precision", present),
        "macro_recall_present": mean_over("recall", present),
        "macro_f1_present": mean_over("f1", present),
        "auc_macro_ovr_present": mean_over("auc", present),
        # Balanced accuracy is the mean per-class recall, so restricting it is
        # the same operation as restricting the macro recall. It is kept even
        # though sklearn already restricts it (see the note below): if this and
        # the registry's balanced_accuracy ever disagree, one of the two
        # assumptions in that note has stopped being true.
        "balanced_accuracy_present": mean_over("recall", present),
        "n_predicted_absent_class": n_absent_pred,
        "frac_predicted_absent_class": (float(n_absent_pred) / len(pred)
                                        if len(pred) else float("nan")),
        "label_space_note": (
            "Only SOME of the registry metrics are distorted by an absent "
            "class, and the difference is not obvious, so it is spelled out. "
            "AFFECTED: macro_precision, macro_recall and macro_f1 - compute_all "
            "asks sklearn for all 5 labels and then takes a plain mean, so a "
            "class that cannot occur contributes a 0 and lowers each by 1/5 per "
            "absent class. Quote macro_f1_present instead, naming "
            "classes_absent. NOT AFFECTED: accuracy; balanced_accuracy, because "
            "sklearn averages recall over the classes present in y_true only; "
            "auc_macro_ovr and auc_weighted_ovr, because per_class_auc returns "
            "nan for an absent class and the mean is a nanmean; weighted_f1, "
            "because its weight is the class support, which is 0; and the "
            "calibration and cost metrics, which are per-sample. The *_present "
            "entries for those should equal the registry values, and are kept "
            "as a cross-check rather than as a correction."
            if absent else
            "All 5 classes occur here, so the *_present figures are identical to "
            "the registry macros."),
    }
    if absent:
        # An absent class is "not available", never zero. A zero would enter the
        # macro average and drag it down as though the model had failed on a
        # class the dataset does not contain.
        out["classes_absent_reason"] = {
            CLASS_NAMES[k]: f"no {dataset} folder maps to it"
            for k in absent}
    return out


def restrict_probs(probs, absent):
    """
    Forced choice among the classes that exist: zero the impossible columns and
    renormalise.

    A different protocol, not a correction - it hands the model a fact a deployed
    model would not have - which is why it is opt-in and why the run id it
    produces carries a `_restricted` suffix.
    """
    p = np.asarray(probs, dtype=np.float64).copy()
    p[:, list(absent)] = 0.0
    return (p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)


# --------------------------------------------------------------------------
# protocol 2: fine-tune
# --------------------------------------------------------------------------

def finetune(model, loaders, loss_cfg, device, writer, args):
    """
    Continue training on the external train split, select on external val
    macro-F1, return the best weights.

    The same three guards engine/trainer.py enforces, for the same reasons:
    selection reads validation only, the test split is left alone until the
    caller scores it once with these weights restored, and every metric comes
    from compute_all. The optimiser, the parameter grouping and the
    warmup+cosine schedule are the trainer's own, imported rather than restated.
    """
    loss_fn = build_loss(loss_cfg)
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn = loss_fn.to(device)

    optimizer = torch.optim.AdamW(_param_groups(model, args.weight_decay),
                                  lr=args.lr, betas=(0.9, 0.999))
    steps = max(1, len(loaders["train"]))
    scheduler = _cosine_with_warmup(optimizer,
                                    warmup_steps=args.warmup_epochs * steps,
                                    total_steps=args.epochs * steps)

    best_f1, best_epoch, best_state, stale, epochs_run = -1.0, -1, None, 0, 0
    for epoch in range(args.epochs):
        t0 = time.perf_counter()
        lr_now = float(optimizer.param_groups[0]["lr"])
        model.train()
        seen = correct = bad = 0
        loss_sum = 0.0

        for images, targets, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type,
                                    dtype=torch.bfloat16, enabled=args.amp):
                outputs = model(images)
                loss, _ = loss_fn(outputs, targets, epoch)
            if not torch.isfinite(loss):
                # Step the schedule anyway, so a skipped step cannot silently
                # stretch the cosine - the rule engine/trainer.py applies.
                bad += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue
            loss.backward()
            optimizer.step()
            scheduler.step()
            n = int(targets.shape[0])
            seen += n
            loss_sum += float(loss.detach()) * n
            correct += int((outputs["logits"].detach().argmax(-1) == targets).sum())

        if seen == 0:
            raise RuntimeError(f"epoch {epoch}: every step had a non-finite loss")

        val = evaluate(model, loaders["val"], device, amp=args.amp)
        val_metrics = compute_all(val["probs"], val["labels"],
                                  uncertainty=val["uncertainty"])
        val_f1 = float(val_metrics["macro_f1"])
        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = {k: v.detach().to("cpu").clone()
                          for k, v in model.state_dict().items()}
        else:
            stale += 1

        writer.log_epoch(
            epoch, lr=lr_now, train_loss=loss_sum / seen,
            train_acc=correct / seen, bad_steps=bad,
            epoch_seconds=round(time.perf_counter() - t0, 3),
            is_best=int(improved), val_macro_f1=val_f1,
            val_accuracy=float(val_metrics["accuracy"]),
            val_balanced_accuracy=float(val_metrics["balanced_accuracy"]))
        epochs_run = epoch + 1
        print(f"  epoch {epoch:>3}  lr {lr_now:.2e}  loss {loss_sum / seen:.4f}  "
              f"acc {correct / seen:.4f}  val_f1 {val_f1:.4f}  "
              f"{time.perf_counter() - t0:.1f}s{'  *best' if improved else ''}")

        if stale >= args.patience:
            print(f"  early stop: {stale} epochs without a val macro-F1 gain "
                  f"(best {best_f1:.4f} @ epoch {best_epoch})")
            break

    if best_state is None:
        raise RuntimeError("no epoch produced a validation score")
    return best_state, best_f1, best_epoch, epochs_run


# --------------------------------------------------------------------------
# one protocol, one fold, one immutable run directory
# --------------------------------------------------------------------------

def run_one(args, fold, protocol, frames):
    eval_frame, split_frame = frames
    run_dir, ckpt = resolve_source(args, fold)
    fold = source_fold(run_dir, fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    determinism = seed_everything(args.seed)

    print(f"\n=== {protocol}  fold {fold}  <- {ext.rel_path(ckpt)}")
    model, model_cfg, src_cfg = load_source_model(run_dir, ckpt, device)
    src_variant = str(src_cfg.get("variant") or args.variant)

    if protocol == "finetune":
        if split_frame is None:
            raise SystemExit(
                f"error: no {ext.rel_path(ext.splits_path(args.dataset))}, so "
                "there is no external train/val/test split to fine-tune on. "
                "Build it with Codes/scripts/build_external_manifests.py.")
        keep = set(eval_frame["relpath"])
        sub = split_frame[split_frame["relpath"].isin(keep)]
        parts = {name: sub[sub["split"] == name].reset_index(drop=True)
                 for name in ("train", "val", "test")}
        if any(p.empty for p in parts.values()):
            empty = [n for n, p in parts.items() if p.empty]
            raise SystemExit(f"error: external split(s) {empty} are empty "
                             f"(--limit {args.limit} is probably too small)")
        scored = parts["test"]
    else:
        parts = None
        scored = eval_frame

    labels = scored["label"].to_numpy(dtype=np.int64)
    present, absent = present_absent(labels)
    if args.restrict_labels and not absent:
        raise SystemExit(
            "error: --restrict-labels was given but all 5 classes occur in this "
            "evaluation set, so the restricted run would be an unlabelled "
            "duplicate of the unrestricted one.")

    variant = (f"{src_variant}_zeroshot" if protocol == "zeroshot"
               else f"{src_variant}_finetune{args.epochs}")
    if args.restrict_labels:
        variant += "_restricted"

    smoke = []
    if args.limit:
        smoke.append(f"--limit {args.limit} images per class")
    if protocol == "finetune" and args.epochs < 50:
        smoke.append(f"only {args.epochs} fine-tune epochs")
    notes = [f"{protocol} on {args.dataset} from {run_dir.name}"]
    if smoke:
        notes.append("SMOKE TEST: " + "; ".join(smoke))

    # image_root records where the pixels came from. For an external run that is
    # not a key into contracts.IMAGE_ROOTS, so the resolved path goes in - the
    # registry column then still answers the question it is there to answer.
    data_cfg = DataConfig(
        image_root=ext.rel_path(ext.resolve_root(args.dataset)),
        img_size=model_cfg.img_size, batch_size=args.batch_size,
        num_workers=args.num_workers,
        balance=("none" if protocol == "zeroshot"
                 else str(src_cfg.get("data", {}).get("balance", "none"))),
        augment=("none" if protocol == "zeroshot" else args.augment))

    src_loss = dict(src_cfg.get("loss") or {})
    loss_cfg = LossConfig(name=str(src_loss.get("name", "ce")),
                          label_smoothing=float(src_loss.get("label_smoothing", 0.0)))
    weight_note = "not applicable: nothing is trained in the zero-shot protocol"
    if protocol == "finetune":
        weight_note = "unweighted loss, so no class weights are involved"
        if loss_cfg.name in ("weighted_ce", "focal"):
            # The source run's class weights are GastroPath train-fold inverse
            # frequencies. Reusing them would weight this dataset by another
            # dataset's class balance, and where the mapping leaves a class
            # empty would put weight on a class that cannot occur.
            counts = class_counts(parts["train"]["label"].to_numpy(np.int64))
            weights = inverse_frequency_weights(counts)
            loss_cfg = LossConfig(
                name=loss_cfg.name, label_smoothing=loss_cfg.label_smoothing,
                class_weights=tuple(float(w) for w in weights))
            weight_note = ("recomputed from the EXTERNAL train split, not "
                           "inherited from the source GastroPath fold")

    cfg = RunConfig(
        model=model_cfg, data=data_cfg, loss=loss_cfg, fold=int(fold),
        seed=int(args.seed), dataset=args.dataset, variant=variant,
        epochs=(0 if protocol == "zeroshot" else args.epochs),
        lr=(0.0 if protocol == "zeroshot" else args.lr),
        weight_decay=args.weight_decay,
        warmup_epochs=(0 if protocol == "zeroshot" else args.warmup_epochs),
        amp=bool(args.amp), early_stop_patience=args.patience,
        notes=" | ".join(notes))

    print(f"  run_id {cfg.run_id}")
    print(f"  scoring {len(scored)} image(s); classes present "
          f"{[CLASS_NAMES[k] for k in present]}"
          + (f"; ABSENT {[CLASS_NAMES[k] for k in absent]}" if absent else ""))

    writer = RunWriter(cfg)
    t0 = time.perf_counter()
    best_val_f1 = best_epoch = epochs_run = checkpoint_state = None

    if protocol == "finetune":
        loaders = {
            "train": train_loader(args, parts["train"], model_cfg.img_size),
            "val": eval_loader(args, parts["val"], model_cfg.img_size)[0],
        }
        print(f"  fine-tune: {len(parts['train'])} train / {len(parts['val'])} "
              f"val / {len(parts['test'])} test, {args.epochs} epochs @ lr "
              f"{args.lr:g}, loss {loss_cfg.name}")
        checkpoint_state, best_val_f1, best_epoch, epochs_run = finetune(
            model, loaders, loss_cfg, device, writer, args)
        model.load_state_dict(checkpoint_state)
        print(f"  restored best weights from epoch {best_epoch} (val macro-F1 "
              f"{best_val_f1:.4f}); scoring the test split once")

    loader, meta = eval_loader(args, scored, model_cfg.img_size)
    result = evaluate(model, loader, device, amp=False)
    minutes = (time.perf_counter() - t0) / 60.0

    probs = result["probs"]
    if args.restrict_labels:
        probs = restrict_probs(probs, absent)
    # The same cast RunWriter makes before it computes metrics, so the per-class
    # entries the present-class averages are taken from are bit-identical to the
    # ones that land in metrics.json rather than merely close to them.
    probs = np.ascontiguousarray(probs, dtype=np.float32)

    efficiency = (None if args.skip_efficiency
                  else measure_efficiency(model, cfg, device, amp=args.amp))

    extra = build_extra(args, protocol, fold, run_dir, ckpt, meta, eval_frame,
                        parts, probs, labels, result["uncertainty"], present,
                        absent, smoke, weight_note, determinism, best_val_f1,
                        best_epoch, epochs_run, minutes)

    metrics = writer.finish(
        probs, labels, list(meta["test_relpaths"]),
        features=result["features"], evidence=result["evidence"],
        uncertainty=result["uncertainty"], efficiency=efficiency,
        checkpoint_state=checkpoint_state, extra_metrics=extra)

    report(metrics, protocol, absent)
    return metrics


# --------------------------------------------------------------------------
# what a reviewer reads: every decision, in the run's own metrics.json
# --------------------------------------------------------------------------

def build_extra(args, protocol, fold, run_dir, ckpt, meta, eval_frame, parts,
                probs, labels, uncertainty, present, absent, smoke, weight_note,
                determinism, best_val_f1, best_epoch, epochs_run, minutes):
    """
    The extra_metrics payload.

    compute_all is called here on the same float32 array RunWriter is about to
    store, purely so the present-class averages can be taken over ITS per-class
    entries. Same single implementation, same input, called twice - nothing is
    recomputed differently.
    """
    metrics = compute_all(probs, labels, cost_matrix=COST_MATRIX,
                          uncertainty=uncertainty)
    extra = restricted_summary(metrics, probs, present, absent, args.dataset)

    def counts_of(frame):
        return {CLASS_NAMES[k]: int(c) for k, c in
                enumerate(class_counts(frame["label"].to_numpy(np.int64)))}

    # Zero-shot scores every mapped image while fine-tune scores only its test
    # split, so the headline numbers sit on different denominators. This is the
    # zero-shot score on exactly the rows a fine-tune run tests on, which is the
    # only pair that may legitimately be subtracted.
    if protocol == "zeroshot" and args.split_rows is not None:
        rows = np.flatnonzero(eval_frame["relpath"].isin(args.split_rows).to_numpy())
        if rows.size:
            sub = compute_all(probs[rows], labels[rows], cost_matrix=COST_MATRIX)
            extra["on_finetune_test_split"] = {
                "n": int(rows.size),
                "accuracy": sub["accuracy"],
                "macro_f1": sub["macro_f1"],
                "macro_f1_present": (float(np.mean([sub[f"f1_{k}"]
                                                    for k in present]))
                                     if present else float("nan")),
                "why": "the same rows a fine-tune run of this dataset tests on "
                       f"({ext.rel_path(ext.splits_path(args.dataset))}). "
                       "Compare the two protocols on THIS number, not on the "
                       "headline zero-shot one, which uses every mapped image.",
            }

    extra.update({
        "protocol": protocol,
        "protocol_meaning": PROTOCOL_MEANING[protocol],
        "external_dataset": args.dataset,
        "external_root": meta["preprocess"]["image_root"],
        "source_run_id": run_dir.name,
        "source_checkpoint": ext.rel_path(ckpt),
        "source_gastropath_fold": int(fold),
        "n_train": len(parts["train"]) if parts else 0,
        "n_val": len(parts["val"]) if parts else 0,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_val_macro_f1": (None if best_val_f1 is None
                              else round(float(best_val_f1), 6)),
        "train_minutes": round(float(minutes), 4),
        "selection_metric": ("val_macro_f1 on the external val split"
                             if protocol == "finetune"
                             else "not applicable: nothing was trained"),
        "restrict_labels": bool(args.restrict_labels),
        "restrict_labels_meaning": (
            "the columns for classes that cannot occur were zeroed and each row "
            "renormalised: forced choice among the classes that exist, which is "
            "information a deployed model would not have"
            if args.restrict_labels else
            "off - the model made a free 5-way choice, so predicting a class "
            "this dataset cannot contain counts as an error"),
        "checkpoint_written": protocol == "finetune",
        "checkpoint_note": (
            "checkpoint.pt is not written for a zero-shot run: the weights are "
            f"unchanged from {ext.rel_path(ckpt)}, and copying them per fold "
            "would store the same tensors five times"
            if protocol == "zeroshot" else
            "checkpoint.pt holds the fine-tuned weights selected on external "
            "validation macro-F1"),
        "class_weight_source": weight_note,
        "air_note": AIR_NOTE,
        # Pointers, not copies: data/external.py owns these and a second copy
        # here would be free to drift.
        "label_mapping_owner": "Codes/src/data/external.py",
        "label_mapping_json": ext.rel_path(ext.LABEL_MAPPING_JSON),
        "mapping_table_csv": ext.rel_path(ext.T6_MAPPING_CSV),
        "mapping_principle": ext.MAPPING_PRINCIPLE,
        "label_mapping": {c: sorted(f for f, t in
                                    ext.mapping_for(args.dataset).items()
                                    if t == c) for c in CLASS_NAMES},
        "excluded_folders": ext.EXCLUSIONS[args.dataset],
        "coverage": meta["coverage"],
        "n_classes_evaluable": meta["n_classes_evaluable"],
        "dataset_caveats": meta["notes"],
        "preprocessing": meta["preprocess"],
        "eval_class_counts": counts_of(eval_frame if protocol == "zeroshot"
                                       else parts["test"]),
        "n_images_in_manifest": int(len(eval_frame)),
        "n_images_scored": int(len(labels)),
        "index_fingerprint": index_fingerprint(meta["test_relpaths"]),
        "index_fingerprint_note": "sha1 of the ordered scored image list; two "
                                  "runs are comparable only if it matches",
        "subsampled": bool(args.limit),
        "limit_per_class": int(args.limit) if args.limit else None,
        "smoke_test": bool(smoke),
        "smoke_test_reason": "; ".join(smoke) if smoke else "full settings",
        "determinism_guaranteed": "; ".join(determinism["guaranteed"]),
        "determinism_not_guaranteed": "; ".join(determinism["not_guaranteed"]),
        "generated_utc": _now_iso(),
        "argv": sys.argv[1:],
    })
    if protocol == "finetune":
        extra["finetune_split"] = {
            "source": ext.rel_path(ext.splits_path(args.dataset)),
            "counts": {name: counts_of(parts[name])
                       for name in ("train", "val", "test")},
            "limitation": FINETUNE_SPLIT_LIMITATION,
        }
    return extra


def report(metrics, protocol, absent):
    """Per-class, then overall, with the absent classes called out by name."""
    print(f"\n  {'class':<14}{'prec':>8}{'rec':>8}{'f1':>8}{'auc':>8}{'n':>7}")
    for k, name in enumerate(CLASS_NAMES):
        tag = "   <- ABSENT, not scorable" if k in absent else ""
        print(f"  {name:<14}{metrics[f'precision_{k}']:>8.4f}"
              f"{metrics[f'recall_{k}']:>8.4f}{metrics[f'f1_{k}']:>8.4f}"
              f"{metrics[f'auc_{k}']:>8.4f}{metrics[f'support_{k}']:>7d}{tag}")
    print("  " + "-" * 53)
    print(f"  accuracy {metrics['accuracy']:.4f}   balanced_acc "
          f"{metrics['balanced_accuracy']:.4f}   ECE {metrics['ece']:.4f}   "
          f"expected_cost {metrics['expected_cost']:.4f}")
    print(f"  macro-F1 over all {NUM_CLASSES} classes        "
          f"{metrics['macro_f1']:.4f}")
    if absent:
        print(f"  macro-F1 over the {metrics['n_classes_present']} present "
              f"classes  {metrics['macro_f1_present']:.4f}   <- quote this; "
              f"absent: {', '.join(metrics['classes_absent'])}")
        print(f"  predicted an impossible class on "
              f"{metrics['n_predicted_absent_class']} image(s) "
              f"({metrics['frac_predicted_absent_class']:.4f})")
    print(f"  {PROTOCOL_MEANING[protocol].split('.')[0]}.")


# --------------------------------------------------------------------------
# the cross-fold view and the summary table
# --------------------------------------------------------------------------

def summary_row(metrics, args, protocol, fold):
    return {
        "dataset": args.dataset, "protocol": protocol,
        "variant": metrics["variant"], "run_id": metrics["run_id"],
        "fold": int(fold), "seed": int(args.seed),
        "n_scored": metrics["n_test"],
        "n_classes_present": metrics["n_classes_present"],
        "classes_absent": "; ".join(metrics["classes_absent"]) or "none",
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1_all5": metrics["macro_f1"],
        "macro_f1_present": metrics["macro_f1_present"],
        "auc_macro_ovr_present": metrics["auc_macro_ovr_present"],
        "ece": metrics["ece"], "expected_cost": metrics["expected_cost"],
        "frac_predicted_absent_class": metrics["frac_predicted_absent_class"],
        "restrict_labels": metrics["restrict_labels"],
        "smoke_test": metrics["smoke_test"],
        "smoke_test_reason": metrics["smoke_test_reason"],
        "index_fingerprint": metrics["index_fingerprint"],
        "source_checkpoint": metrics["source_checkpoint"],
        "protocol_meaning": metrics["protocol_meaning"],
        "timestamp": metrics["timestamp"],
    }


def merge_summary(rows):
    """
    Append or replace, keyed on (dataset, protocol, variant, fold), so re-running
    a fold updates its row instead of adding a second one. Row by row, because
    one frame holding five folds needs five independent replacements.
    """
    keys = ("dataset", "protocol", "variant", "fold")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(SUMMARY_CSV) if SUMMARY_CSV.exists() else None
    for row in rows:
        if old is not None and all(k in old.columns for k in keys):
            mask = np.ones(len(old), dtype=bool)
            for k in keys:
                mask &= old[k].astype(str) == str(row[k])
            old = old[~mask]
        old = pd.concat([old, pd.DataFrame([row])], ignore_index=True) \
            if old is not None else pd.DataFrame([row])
    old.to_csv(SUMMARY_CSV, index=False)


def fold_summary(rows, protocol):
    """
    Mean and spread over folds.

    A single fold's transfer number is noise - the five checkpoints differ only
    in which GastroPath images they never saw - so the across-fold spread is the
    honest headline. At n=5 the sd is descriptive; no test is run on it here, and
    PLAN.md's significance machinery is the place for that.
    """
    sub = [r for r in rows if r["protocol"] == protocol]
    if not sub:
        return
    print(f"\n{protocol}: {len(sub)} fold(s)")
    for col in ("macro_f1_all5", "macro_f1_present", "accuracy",
                "balanced_accuracy"):
        v = np.asarray([r[col] for r in sub], dtype=np.float64)
        sd = f" +/- {v.std(ddof=1):.4f}" if v.size > 1 else ""
        print(f"  {col:<20}{v.mean():.4f}{sd}   "
              f"[{', '.join(f'{x:.4f}' for x in v)}]")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="gastrovision",
                    choices=ext.DATASET_NAMES)
    ap.add_argument("--protocol", default="zeroshot", choices=PROTOCOLS,
                    help="'both' runs zero-shot then fine-tune for each fold")

    src = ap.add_argument_group("source checkpoint")
    src.add_argument("--checkpoint", default="",
                     help="path to a checkpoint.pt; its run's config.yaml must "
                          "sit beside it")
    src.add_argument("--model", default="gastroair")
    src.add_argument("--variant", default="dap_air")
    src.add_argument("--fold", type=int, default=0)
    src.add_argument("--all-folds", action="store_true",
                     help=f"evaluate all {N_FOLDS} GastroPath folds; one fold's "
                          "transfer number is noise")
    src.add_argument("--seed", type=int, default=42)

    ex = ap.add_argument_group("external data")
    ex.add_argument("--limit", type=int, default=0,
                    help="cap images per GastroPath class (0 = all). Marks the "
                         "run smoke_test=true; it is not a result.")
    ex.add_argument("--split-seed", type=int, default=42,
                    help="seed for the --limit subsample only; the fine-tune "
                         "split itself is data.external's frozen artifact")
    ex.add_argument("--geometry", default="pad", choices=ext.GEOMETRIES,
                    help="pad zero-pads to square first, reproducing "
                         "GastroPath's letterbox; stretch distorts the aperture")
    ex.add_argument("--restrict-labels", action="store_true",
                    help="zero the columns for classes this dataset cannot "
                         "contain and renormalise (forced choice)")

    ft = ap.add_argument_group("fine-tune")
    ft.add_argument("--epochs", type=int, default=50)
    ft.add_argument("--lr", type=float, default=3e-5,
                    help="an order below the 3e-4 the source runs used: this "
                         "starts from converged weights, not from ImageNet")
    ft.add_argument("--weight-decay", type=float, default=0.05)
    ft.add_argument("--warmup-epochs", type=int, default=3)
    ft.add_argument("--patience", type=int, default=15)
    ft.add_argument("--augment", default="standard",
                    choices=("none", "standard", "strong"))

    rt = ap.add_argument_group("runtime")
    rt.add_argument("--batch-size", type=int, default=32)
    rt.add_argument("--num-workers", type=int, default=8)
    rt.add_argument("--no-amp", dest="amp", action="store_false")
    rt.add_argument("--skip-efficiency", action="store_true",
                    help="skip the params/FLOPs/latency probe")
    rt.add_argument("--dry-run", action="store_true",
                    help="verify the dataset, print the plan, write nothing")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.checkpoint and args.all_folds:
        raise SystemExit("error: --checkpoint names one run, so it cannot be "
                         "combined with --all-folds; use --variant/--model.")

    # data.external verifies disk against the counts recorded at download time.
    # A partial download is the failure that silently turns into a wrong external
    # result, so it is checked before any GPU work rather than after.
    check = ext.verify_dataset(args.dataset)
    print(f"{args.dataset}  root {check['root']}")
    print(f"  {check['n_images_on_disk']} image(s) in {check['n_folders_on_disk']} "
          f"folder(s); recorded {check['n_images_recorded']} "
          f"({'matches' if check['total_matches_recorded'] else 'DISAGREES'})")
    for row in check["count_mismatches"]:
        print(f"  WARNING {row['external_class']}: {row['found_on_disk']} on disk "
              f"vs {row['recorded']} recorded ({row['delta']:+d})")
    if check["fatal"]:
        raise SystemExit(
            "error: the download and the mapping disagree about which folders "
            f"exist - undecided {check['folders_on_disk_with_no_mapping_decision']}, "
            f"decided but absent {check['folders_decided_but_not_on_disk']}. "
            "Fix Codes/src/data/external.py or the download before scoring.")

    eval_frame, split_frame = load_frames(args)
    labels = eval_frame["label"].to_numpy(dtype=np.int64)
    present, absent = present_absent(labels)
    print(f"  mapped {len(eval_frame)} image(s): " + "  ".join(
        f"{CLASS_NAMES[k]}={c}" for k, c in enumerate(class_counts(labels))))
    if absent:
        print(f"  classes this dataset CANNOT contain: "
              f"{[CLASS_NAMES[k] for k in absent]}")
    print(f"  mapping: {ext.rel_path(ext.LABEL_MAPPING_JSON)} / "
          f"{ext.rel_path(ext.T6_MAPPING_CSV)}")
    for line in ext.DATASET_NOTES[args.dataset]:
        print(f"  caveat: {line}")

    # Carried on args so build_extra can score the zero-shot run on exactly the
    # rows a fine-tune run would test on - the only like-for-like comparison
    # between two protocols with different denominators.
    args.split_rows = (set(split_frame.loc[split_frame["split"] == "test",
                                           "relpath"])
                       if split_frame is not None else None)

    if args.dry_run:
        if split_frame is not None:
            counts = split_frame[split_frame["relpath"].isin(
                set(eval_frame["relpath"]))]["split"].value_counts().to_dict()
            print(f"\ndry run: zero-shot would score {len(eval_frame)}; "
                  f"fine-tune splits {counts}")
        else:
            print(f"\ndry run: zero-shot would score {len(eval_frame)}; no "
                  "split file, so fine-tune is not available")
        print(f"index fingerprint "
              f"{index_fingerprint(eval_frame['relpath'].tolist())}")
        return 0

    protocols = (["zeroshot", "finetune"] if args.protocol == "both"
                 else [args.protocol])
    folds = list(range(N_FOLDS)) if args.all_folds else [args.fold]

    rows = []
    for fold in folds:
        for protocol in protocols:
            metrics = run_one(args, fold, protocol, (eval_frame, split_frame))
            rows.append(summary_row(metrics, args, protocol,
                                    metrics["source_gastropath_fold"]))

    merge_summary(rows)
    print(f"\nwrote {ext.rel_path(SUMMARY_CSV)}")
    for protocol in protocols:
        fold_summary(rows, protocol)
    if "finetune" in protocols:
        print(f"\n{PROTOCOL_MEANING['finetune']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
