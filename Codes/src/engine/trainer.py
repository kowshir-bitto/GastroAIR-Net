"""
Stage S3 - the training and evaluation loop shared by every model in the paper.

One call to run_training() is one model, one fold, one seed and one immutable
directory under Outputs/runs.  Baselines, ablation variants and the proposed
model all go through this same function, so a difference between two rows of T4
can only come from the model, the loss or the fold - never from a differently
written training loop.  That is the whole point of putting it here.

Three guards from PLAN.md 3 are enforced rather than trusted:

  * model selection reads VALIDATION macro-F1 only;
  * the test loader is consumed exactly once, at the very end, with the best
    weights restored (PLAN.md 3.6, "test set touched once");
  * every published metric is computed by analysis.metrics.compute_all, called
    from the writer, so no metric can differ between two runs because of a
    local reimplementation.

Precision is bfloat16 autocast, never fp16.  This is Blackwell, where bf16 is
native, and the cost-sensitive evidential loss exponentiates its logits to get
Dirichlet evidence - an fp16 GradScaler would spend the run fighting overflow
in exactly the term the paper is about.  bf16 has fp32's exponent range, so no
scaler is needed at all.

Balancing, augmentation and Mixup/CutMix are NOT applied here: they belong to
the train fold only and are the data module's business (PLAN.md 3.3).
"""
from __future__ import annotations

import math
import os
import random
import subprocess
import time

import numpy as np
import torch

from contracts import COST_MATRIX, NUM_CLASSES, RUNS_DIR, RunConfig

# Efficiency probe settings.  Fixed constants rather than config knobs so the
# latency column of T8 is measured the same way for every model.
LATENCY_BATCH = 1
LATENCY_WARMUP = 10
LATENCY_ITERS = 50

# Validation metrics carried into history.csv.  A fixed tuple keeps the CSV
# rectangular even if compute_all grows new keys later.
VAL_KEYS = ("accuracy", "balanced_accuracy", "macro_f1", "auc_macro_ovr",
            "nll", "ece", "brier", "expected_cost", "mean_uncertainty")

LATENCY_CAVEAT = ("Latency and peak VRAM are only publishable when measured on "
                  "an idle GPU. gpu_exclusive records whether this GPU looked "
                  "idle at measurement time; if it is false, re-measure with "
                  "Codes/scripts/train.py on an exclusive device before "
                  "putting these numbers in T8.")


# --------------------------------------------------------------------------
# reproducibility
# --------------------------------------------------------------------------

def seed_everything(seed: int) -> dict:
    """
    Seed every RNG we own and turn on the determinism that costs nothing.

    Returns a record of what is and is not guaranteed, which is written into
    the run's metrics so a reader never has to guess how reproducible a number
    was.  Honesty here is cheaper than a reviewer discovering it.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    # cudnn autotuning picks a different algorithm depending on what else the
    # machine is doing, so benchmark=False is part of determinism here, not a
    # performance choice.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    guaranteed = [
        "python random, numpy and torch CPU/CUDA generators seeded from cfg.seed",
        "cudnn.deterministic=True, cudnn.benchmark=False",
        f"float32_matmul_precision={torch.get_float32_matmul_precision()}",
    ]
    not_guaranteed = [
        # use_deterministic_algorithms would raise on the selective scan and on
        # several timm ops, which would make the run impossible rather than
        # reproducible, so it is deliberately left off.
        "torch.use_deterministic_algorithms is NOT enabled: the SSM scan and "
        "some timm ops have no deterministic kernel",
        "atomicAdd-based backward kernels reorder floating-point sums between "
        "runs, so bitwise identity across machines is not claimed",
        "DataLoader worker seeding and shuffle order belong to data/dataset.py",
        "bfloat16 autocast changes accumulation order versus fp32",
    ]
    return {"seed": int(seed), "guaranteed": guaranteed,
            "not_guaranteed": not_guaranteed}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _autocast(device: torch.device, enabled: bool):
    """bf16 autocast, or a no-op context when disabled / on CPU-only runs."""
    return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16,
                              enabled=bool(enabled))


def _unpack_batch(batch):
    """
    (images, labels, indices) per the DatasetFactory contract.

    A 2-tuple is tolerated because evaluate() is also useful on ad-hoc loaders
    (re-evaluating a checkpoint on an external set), but the index is what makes
    predictions joinable back to relpaths, so a training loader really should
    supply it.
    """
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise TypeError("loader must yield (images, labels, indices); got "
                        f"{type(batch).__name__}")
    images, labels = batch[0], batch[1]
    indices = batch[2] if len(batch) > 2 else None
    return images, labels, indices


def _outputs_dict(out):
    """forward() returns a dict (contracts.ClassifierModel). Fail loudly if not."""
    if not isinstance(out, dict) or "logits" not in out:
        raise TypeError("model.forward must return a dict containing 'logits' "
                        f"(contracts.ClassifierModel); got {type(out).__name__}")
    return out


def _dirichlet_alpha(outputs):
    """Dirichlet parameters for an evidential head, or None for a plain one."""
    alpha = outputs.get("alpha")
    if alpha is not None:
        return alpha.float()
    evidence = outputs.get("evidence")
    if evidence is not None:
        return evidence.float() + 1.0
    return None


def _param_groups(model, weight_decay: float):
    """
    No weight decay on biases and on 1-D parameters (norms, class tokens,
    positional embeddings).  Decaying those is the standard ViT/Mamba recipe
    error and it costs accuracy, so it is worth the six lines.
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0}]


def _cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup then cosine decay to zero, stepped per optimiser step."""
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(warmup_steps + 1, int(total_steps))

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / float(warmup_steps + 1)
        progress = (step - warmup_steps) / float(total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)


def _loader_size(loader) -> int:
    dataset = getattr(loader, "dataset", None)
    try:
        return int(len(dataset))
    except TypeError:
        return -1


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device, *, amp: bool = False) -> dict:
    """
    Run a loader through the model and stack everything it produced.

    Returns a dict with fixed keys so callers never branch on model type:

        probs        (N, 5) float32   always
        labels       (N,)   int64     always
        indices      (N,)   int64     or None if the loader omits them
        logits       (N, 5) float32   always
        features     (N, D) float32   or None
        evidence     (N, 5) float32   or None
        uncertainty  (N,)   float32   or None

    Probabilities come from the Dirichlet mean alpha/sum(alpha) for an
    evidential head and from softmax otherwise; uncertainty is the standard
    Dirichlet vacuity K/sum(alpha) and is None for a plain classifier, because
    a softmax entropy is a different quantity and putting it in the same column
    would silently mix two definitions in R10 and T9.

    amp defaults to False: the stored test probabilities are a published
    artifact and bf16 has only ~3 decimal digits of mantissa, which is visible
    in ECE.  The trainer turns amp on for the per-epoch validation pass, where
    only the ranking of macro-F1 matters.
    """
    model.eval()
    chunks = {"probs": [], "labels": [], "logits": [], "indices": [],
              "features": [], "evidence": [], "uncertainty": []}

    for batch in loader:
        images, labels, indices = _unpack_batch(batch)
        images = images.to(device, non_blocking=True)
        with _autocast(device, amp):
            outputs = _outputs_dict(model(images))

        logits = outputs["logits"].float()
        alpha = _dirichlet_alpha(outputs)
        if alpha is None:
            probs = torch.softmax(logits, dim=-1)
        else:
            total = alpha.sum(dim=-1, keepdim=True)
            probs = alpha / total
            chunks["uncertainty"].append(
                (NUM_CLASSES / total.squeeze(-1)).cpu())
            evidence = outputs.get("evidence")
            evidence = alpha - 1.0 if evidence is None else evidence.float()
            chunks["evidence"].append(evidence.cpu())

        chunks["probs"].append(probs.cpu())
        chunks["logits"].append(logits.cpu())
        chunks["labels"].append(labels.detach().cpu())
        if indices is not None:
            chunks["indices"].append(indices.detach().cpu())
        features = outputs.get("features")
        if features is not None:
            chunks["features"].append(features.float().cpu())

    if not chunks["probs"]:
        raise RuntimeError("loader produced no batches")

    n = sum(c.shape[0] for c in chunks["probs"])
    out = {
        "probs": torch.cat(chunks["probs"]).numpy().astype(np.float32),
        "labels": torch.cat(chunks["labels"]).numpy().astype(np.int64),
        "logits": torch.cat(chunks["logits"]).numpy().astype(np.float32),
    }
    for key, dtype in (("indices", np.int64), ("features", np.float32),
                       ("evidence", np.float32), ("uncertainty", np.float32)):
        parts = chunks[key]
        # A key is all-or-nothing: a model that emits features for some batches
        # only would silently produce a features.npy shorter than probs.npy.
        if not parts:
            out[key] = None
            continue
        got = sum(p.shape[0] for p in parts)
        if got != n:
            raise RuntimeError(f"model emitted '{key}' for only {got}/{n} "
                               "samples; the saved array would not line up "
                               "with probs.npy")
        out[key] = torch.cat(parts).numpy().astype(dtype)
    return out


def _align_to_index_order(result: dict, relpaths):
    """
    Put rows in the fold's canonical sample order.

    val/test loaders are contractually shuffle=False, so iteration order already
    equals index order and this is a no-op.  It exists because if that ever
    stops holding, probs.npy and sample_ids.csv would be silently misaligned and
    every per-sample analysis (R12, the error atlas) would be quietly wrong -
    the kind of bug nobody finds by looking at accuracy.
    """
    indices = result.get("indices")
    n = result["probs"].shape[0]
    if indices is None or np.array_equal(indices, np.arange(n)):
        return result, relpaths
    if sorted(indices.tolist()) != list(range(n)):
        print("  WARNING: loader indices are not a 0..N-1 permutation; rows are "
              "left in iteration order and joined to relpaths positionally")
        return result, relpaths

    print("  WARNING: loader did not iterate in index order; reordering rows")
    order = np.argsort(indices)
    fixed = {k: (v[order] if isinstance(v, np.ndarray) and v.shape[0] == n else v)
             for k, v in result.items()}
    if relpaths is not None and len(relpaths) == n:
        relpaths = [relpaths[i] for i in order]
    return fixed, relpaths


# --------------------------------------------------------------------------
# efficiency probe
# --------------------------------------------------------------------------

def _gpu_is_exclusive(device):
    """
    Best-effort check that nothing else is computing on this GPU.

    This box is shared, so a latency number measured while three other jobs are
    resident is not a property of the model.  GASTRO_GPU_EXCLUSIVE=1 lets an
    operator who knows the GPU is idle assert it directly.
    """
    override = os.environ.get("GASTRO_GPU_EXCLUSIVE")
    if override is not None:
        return (override.strip().lower() in ("1", "true", "yes"),
                "GASTRO_GPU_EXCLUSIVE env override", -1)
    if device.type != "cuda":
        return False, "not a cuda device", -1
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True).stdout
        pids = [int(p) for p in out.split() if p.strip().isdigit()]
        others = [p for p in pids if p != os.getpid()]
        return len(others) == 0, "nvidia-smi compute-apps", len(others)
    except Exception as exc:                                       # noqa: BLE001
        return False, f"unavailable ({type(exc).__name__}: {exc})", -1


def _count_flops(model, sample):
    """
    Forward FLOPs for one image via torch's dispatch-level counter.

    torch counts a k-length dot product as 2k FLOPs, whereas the ResNet/ViT
    literature quotes multiply-accumulates (ResNet50 = 4.1 "GFLOPs" is really
    4.1 GMACs).  We report MACs so T8 is comparable with published numbers, and
    keep the raw figure alongside it so the convention is not ambiguous.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception as exc:                                       # noqa: BLE001
        print(f"  [efficiency] no FLOP counter available ({exc})")
        return None
    counter = FlopCounterMode(display=False)
    try:
        with counter, torch.no_grad():
            model(sample)
        return int(counter.get_total_flops())
    except Exception as exc:                                       # noqa: BLE001
        print(f"  [efficiency] FLOP counting failed ({type(exc).__name__}: {exc})")
        return None


def measure_efficiency(model, cfg: RunConfig, device, *, amp: bool = False,
                       train_peak_bytes=None, train_peak_reserved=None) -> dict:
    """
    params / FLOPs / latency / peak VRAM for T8 and R9.

    Latency is per-image (batch 1) with a synchronise around every iteration,
    which is what a clinical deployment number means; a batched throughput
    figure would flatter every model equally and answer a different question.
    peak_vram_mb is the TRAINING peak, since that is the resource that decides
    whether a reader can reproduce the run; the inference peak is reported
    separately.
    """
    model.eval()
    size = int(cfg.model.img_size)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    sample = torch.randn(LATENCY_BATCH, 3, size, size, device=device)

    raw_flops = _count_flops(model, sample)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    times = []
    with torch.no_grad(), _autocast(device, amp):
        for _ in range(LATENCY_WARMUP):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(LATENCY_ITERS):
            t0 = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    times = np.asarray(times, dtype=np.float64)

    exclusive, method, n_others = _gpu_is_exclusive(device)
    infer_peak = (torch.cuda.max_memory_allocated(device)
                  if device.type == "cuda" else 0)

    def as_mb(value):
        return None if value is None else round(value / (1024.0 ** 2), 2)

    return {
        "params_m": round(total / 1e6, 4),
        "params_total": int(total),
        "params_trainable": int(trainable),
        "gflops": None if raw_flops is None else round(raw_flops / 2.0 / 1e9, 4),
        "gflops_convention": "multiply-accumulates (MACs) for one forward pass, "
                             "matching the ResNet/ViT literature",
        "raw_gflops_torch": None if raw_flops is None else round(raw_flops / 1e9, 4),
        "flops_input_shape": [LATENCY_BATCH, 3, size, size],
        "latency_ms": round(float(times.mean()), 4),
        "latency_std_ms": round(float(times.std(ddof=1)), 4) if times.size > 1 else 0.0,
        "latency_p50_ms": round(float(np.percentile(times, 50)), 4),
        "latency_p90_ms": round(float(np.percentile(times, 90)), 4),
        "latency_batch_size": LATENCY_BATCH,
        "latency_warmup_iters": LATENCY_WARMUP,
        "latency_timed_iters": LATENCY_ITERS,
        "latency_precision": "bfloat16 autocast" if amp else "float32",
        "peak_vram_mb": as_mb(train_peak_bytes),
        "peak_vram_reserved_mb": as_mb(train_peak_reserved),
        "peak_vram_infer_mb": as_mb(infer_peak),
        "peak_vram_scope": "peak_vram_mb is the training peak "
                           "(torch.cuda.max_memory_allocated over the fit loop)",
        "gpu_exclusive": bool(exclusive),
        "gpu_exclusive_method": method,
        "other_gpu_processes": int(n_others),
        "device": (torch.cuda.get_device_name(device)
                   if device.type == "cuda" else "cpu"),
        "torch_version": torch.__version__,
        "note": LATENCY_CAVEAT,
    }


# --------------------------------------------------------------------------
# the loop
# --------------------------------------------------------------------------

def run_training(cfg: RunConfig) -> dict:
    """
    Train one model on one fold and persist everything through RunWriter.

    Returns {"run_id", "artifact_dir", "metrics", "efficiency", "history_tail",
    "epochs_run", "best_epoch", "best_val_macro_f1", "train_minutes",
    "determinism"}.  The metrics come back from writer.finish(), which is the
    only place they are computed.
    """
    # Imported at call time, not module import time: this keeps trainer.py
    # importable (and evaluate() usable) without dragging in timm and the SSM
    # backend probe, and it lets a test substitute stand-ins.
    from analysis.metrics import compute_all
    from data.dataset import build_loaders
    from engine.run_writer import RunWriter
    from losses.factory import build_loss
    from models.factory import build_model

    if cfg.epochs < 1:
        raise ValueError(f"cfg.epochs must be >= 1, got {cfg.epochs}")

    # RunWriter refuses an existing run directory, but it is constructed after
    # the loaders are built, and finding out 90 seconds in is annoying.
    run_dir = RUNS_DIR / cfg.run_id
    if run_dir.exists():
        raise FileExistsError(
            f"{run_dir} already exists and run directories are immutable. "
            "Use a new seed or a new variant (PLAN.md 2).")
    if cfg.variant and cfg.variant not in cfg.model.name:
        print(f"NOTE: variant={cfg.variant!r} is not part of run_id "
              f"{cfg.run_id!r}; two variants sharing model.name and seed will "
              "collide on the same run directory.")

    determinism = seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== {cfg.run_id}")
    print(f"device {device}  amp {'bf16' if cfg.amp else 'off'}  "
          f"epochs {cfg.epochs}  patience {cfg.early_stop_patience}")
    for line in determinism["not_guaranteed"]:
        print(f"  determinism caveat: {line}")

    if cfg.data.mixup_alpha or cfg.data.cutmix_alpha:
        print("  NOTE: mixup/cutmix alphas are set. The trainer does not mix; "
              "DataConfig owns those knobs so the train fold only is touched.")

    # ---- data -------------------------------------------------------------
    train_loader, val_loader, test_loader, meta = build_loaders(cfg.data, cfg.fold)
    meta = meta or {}
    test_relpaths = meta.get("test_relpaths")
    if not test_relpaths:
        raise KeyError("build_loaders meta must carry 'test_relpaths'; without "
                       "it probs.npy rows cannot be joined back to images (R12)")
    n_train = _loader_size(train_loader)
    if n_train < 0 and meta.get("train_counts") is not None:
        n_train = int(sum(meta["train_counts"]))
    n_val, n_test = _loader_size(val_loader), _loader_size(test_loader)
    print(f"n_train {n_train}  n_val {n_val}  n_test {n_test}  "
          f"batches/epoch {len(train_loader)}")

    # ---- model / loss / optimiser -----------------------------------------
    model = build_model(cfg.model).to(device)

    loss_cfg = cfg.loss
    if (cfg.data.balance == "class_weights" and loss_cfg.class_weights is None
            and meta.get("class_weights") is not None):
        # The weights are a property of the train fold, so only the data module
        # can compute them; LossConfig is the only thing build_loss sees.  This
        # is the bridge between the two, and it is recorded in config.yaml
        # because the writer snapshots the config used below.
        import dataclasses
        weights = tuple(float(w) for w in np.asarray(meta["class_weights"]).ravel())
        loss_cfg = dataclasses.replace(loss_cfg, class_weights=weights)
        cfg = dataclasses.replace(cfg, loss=loss_cfg)
        print(f"  class weights from train fold: "
              f"{[round(w, 3) for w in weights]}")
    loss_fn = build_loss(loss_cfg)
    # The losses keep their class weights and cost matrix in registered buffers,
    # which stay on CPU until something moves them. Without this the first
    # backward on GPU dies with a device mismatch deep inside nll_loss.
    if isinstance(loss_fn, torch.nn.Module):
        loss_fn = loss_fn.to(device)

    optimizer = torch.optim.AdamW(_param_groups(model, cfg.weight_decay),
                                  lr=cfg.lr, betas=(0.9, 0.999))
    steps_per_epoch = max(1, len(train_loader))
    scheduler = _cosine_with_warmup(optimizer,
                                    warmup_steps=cfg.warmup_epochs * steps_per_epoch,
                                    total_steps=cfg.epochs * steps_per_epoch)

    writer = RunWriter(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ---- fit --------------------------------------------------------------
    best_f1, best_epoch, best_state = -1.0, -1, None
    stale, epochs_run, part_names = 0, 0, []
    fit_start = time.perf_counter()

    for epoch in range(cfg.epochs):
        epoch_start = time.perf_counter()
        lr_now = float(optimizer.param_groups[0]["lr"])
        model.train()
        seen = correct = bad_steps = 0
        loss_sum, part_sums = 0.0, {}

        for batch in train_loader:
            images, targets, _ = _unpack_batch(batch)
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, cfg.amp):
                outputs = _outputs_dict(model(images))
                loss, parts = loss_fn(outputs, targets, epoch)

            if not torch.isfinite(loss):
                # Skip the step but keep the schedule on wall-clock steps, so a
                # transient non-finite loss cannot silently stretch the cosine.
                bad_steps += 1
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue

            loss.backward()
            optimizer.step()
            scheduler.step()

            n = int(targets.shape[0])
            seen += n
            loss_sum += float(loss.detach()) * n
            correct += int((outputs["logits"].detach().argmax(dim=-1)
                            == targets).sum())
            for name, value in (parts or {}).items():
                part_sums[name] = part_sums.get(name, 0.0) + float(value) * n

        if seen == 0:
            raise RuntimeError(f"epoch {epoch}: every step had a non-finite "
                               f"loss ({bad_steps} steps)")

        # Every part name seen so far is logged every epoch, with 0.0 where the
        # loss did not report it, so a component that only switches on once KL
        # annealing starts cannot make history.csv ragged from that epoch back.
        # It can still widen it forwards, which is worth saying out loud.
        for name in part_sums:
            if name not in part_names:
                part_names.append(name)
                if epoch > 0:
                    print(f"  NOTE: loss reported a new component {name!r} at "
                          "epoch {epoch}; history.csv gains a column here. A "
                          "LossFn should ideally report a fixed set of parts.")

        val = evaluate(model, val_loader, device, amp=cfg.amp)
        val_metrics = compute_all(val["probs"], val["labels"],
                                  cost_matrix=COST_MATRIX,
                                  uncertainty=val["uncertainty"])
        val_f1 = float(val_metrics["macro_f1"])

        improved = val_f1 > best_f1
        if improved:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            best_state = {k: v.detach().to("cpu").clone()
                          for k, v in model.state_dict().items()}
        else:
            stale += 1

        row = {"lr": lr_now,
               "train_loss": loss_sum / seen,
               "train_acc": correct / seen,
               "bad_steps": bad_steps,
               "epoch_seconds": round(time.perf_counter() - epoch_start, 3),
               "is_best": int(improved)}
        for name in part_names:
            row[f"train_{name}"] = part_sums.get(name, 0.0) / seen
        for key in VAL_KEYS:
            row[f"val_{key}"] = float(val_metrics.get(key, float("nan")))
        writer.log_epoch(epoch, **row)
        epochs_run = epoch + 1

        print(f"  epoch {epoch:>3}  lr {lr_now:.2e}  "
              f"train_loss {row['train_loss']:.4f}  train_acc {row['train_acc']:.4f}  "
              f"val_f1 {val_f1:.4f}  val_acc {row['val_accuracy']:.4f}  "
              f"{row['epoch_seconds']:.1f}s"
              f"{'  *best' if improved else ''}"
              f"{f'  [{bad_steps} non-finite steps]' if bad_steps else ''}")

        if stale >= cfg.early_stop_patience:
            print(f"  early stop: {stale} epochs without a val macro-F1 "
                  f"improvement (best {best_f1:.4f} @ epoch {best_epoch})")
            break

    train_minutes = (time.perf_counter() - fit_start) / 60.0
    train_peak = (torch.cuda.max_memory_allocated(device)
                  if device.type == "cuda" else None)
    train_peak_reserved = (torch.cuda.max_memory_reserved(device)
                           if device.type == "cuda" else None)

    # ---- test, exactly once, on the restored best weights ------------------
    if best_state is None:
        raise RuntimeError("no epoch produced a validation score")
    model.load_state_dict(best_state)
    print(f"restored best weights from epoch {best_epoch} "
          f"(val macro-F1 {best_f1:.4f}); evaluating test set once")
    test = evaluate(model, test_loader, device, amp=False)
    test, test_relpaths = _align_to_index_order(test, list(test_relpaths))
    if len(test_relpaths) != test["probs"].shape[0]:
        raise ValueError(f"meta['test_relpaths'] has {len(test_relpaths)} entries "
                         f"but the test loader yielded {test['probs'].shape[0]} "
                         "rows; sample_ids.csv would not be joinable")

    efficiency = measure_efficiency(model, cfg, device, amp=cfg.amp,
                                    train_peak_bytes=train_peak,
                                    train_peak_reserved=train_peak_reserved)
    if not efficiency["gpu_exclusive"]:
        print("  WARNING: GPU did not look exclusive "
              f"({efficiency['gpu_exclusive_method']}, "
              f"{efficiency['other_gpu_processes']} other process(es)). "
              "latency_ms and peak VRAM are indicative only.")

    extra = {
        "n_train": n_train, "n_val": n_val, "n_test": n_test,
        "epochs_run": epochs_run, "best_epoch": best_epoch,
        "train_minutes": round(train_minutes, 4),
        "best_val_macro_f1": round(best_f1, 6),
        "early_stopped": int(epochs_run < cfg.epochs),
        "selection_metric": "val_macro_f1",
        "determinism_guaranteed": "; ".join(determinism["guaranteed"]),
        "determinism_not_guaranteed": "; ".join(determinism["not_guaranteed"]),
    }
    metrics = writer.finish(
        test["probs"], test["labels"], test_relpaths,
        features=test["features"], evidence=test["evidence"],
        uncertainty=test["uncertainty"], efficiency=efficiency,
        checkpoint_state=best_state, extra_metrics=extra)
    metrics = metrics or {}

    print(f"test  acc {metrics.get('accuracy', float('nan')):.4f}  "
          f"macro-F1 {metrics.get('macro_f1', float('nan')):.4f}  "
          f"AUC {metrics.get('auc_macro_ovr', float('nan')):.4f}  "
          f"ECE {metrics.get('ece', float('nan')):.4f}")
    print(f"wrote {run_dir}")

    return {"run_id": cfg.run_id, "artifact_dir": str(run_dir),
            "metrics": metrics, "efficiency": efficiency,
            "epochs_run": epochs_run, "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "train_minutes": round(train_minutes, 4),
            "determinism": determinism}
