"""
Re-measure T8 latency under a protocol that survives a shared GPU.

Why this script exists
----------------------
Every `efficiency.json` written during training carries `gpu_exclusive: false`,
and the numbers show it: `dap_air` timed at 2.75 ms and `swin_tiny` at 4.65 ms
while having *identical* GFLOPs and nearly identical parameter counts. A 1.47x
gap between two models that do the same arithmetic is not a property of either
model. It is whatever else was on the GPU that afternoon.

The original probe measured each model once, inside its own training job, hours
or days apart. That design confounds `model` with `time`, so no amount of extra
iterations inside a block can fix it - it drives the within-block standard
deviation down while leaving the between-model bias fully intact.

What changes here
-----------------
1. **Interleaving.** All variants are measured in the same process, round-robin,
   with the order rotated every trial. Background load now hits every model
   roughly equally instead of landing on whichever one was training at the time.
2. **Between-trial spread is the error bar.** Within-block std measures how
   steady the clock is over 200 consecutive forwards - always small, and
   therefore misleading. The honest uncertainty is how much a model's median
   moves across trials that are minutes apart, so that is what gets reported.
3. **Median, not mean.** A single scheduler preemption adds a multi-millisecond
   outlier that a 200-sample mean never recovers from.
4. **Batch-32 throughput alongside batch-1 latency.** Batch 1 is the clinically
   meaningful number but leaves the accelerator mostly idle, which is exactly
   the regime where a co-tenant does the most damage. Throughput saturates the
   device and is far more stable; if the two disagree on ranking, that is worth
   knowing before anything is published.
5. **Strict checkpoint load.** The architecture is rebuilt from the stored
   `config.yaml` and the trained weights must load with zero missing keys. This
   is not needed for timing - latency does not depend on weight values - but it
   is a free check that the rebuild is faithful. A partial-config rebuild is the
   bug that once produced AUC 0.5000 across the board; it fails loudly here.

Run artifacts are immutable, so nothing is written back into `Outputs/runs/`.
Results go to `Outputs/tables/T8_latency_remeasure.csv`, which
`viz/analysis_figures.py` joins into T8 when present.

    # ideally after stopping other GPU jobs:
    python Codes/scripts/remeasure_efficiency.py --trials 5

    # to assert the GPU is yours when nvidia-smi cannot tell:
    GASTRO_GPU_EXCLUSIVE=1 python Codes/scripts/remeasure_efficiency.py
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))

from contracts import REGISTRY_CSV, RUNS_DIR, ModelConfig  # noqa: E402
from models.factory import build_model  # noqa: E402

TAB = ROOT / "Outputs" / "tables"

WARMUP = 50           # 10 in the original probe; too few for a cold cuDNN cache
ITERS = 200           # per model per trial
THROUGHPUT_BATCH = 32
THROUGHPUT_ITERS = 30


# --------------------------------------------------------------------------
# machine state
# --------------------------------------------------------------------------

def gpu_util() -> int | None:
    """
    Instantaneous GPU utilisation, percent.

    GB10 does not support `--query-gpu=utilization.gpu`, so this parses the
    human-readable table instead. The utilisation cell is the only percentage
    on the row that also carries the power draw.
    """
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                             timeout=15, check=True).stdout
    except Exception:                                              # noqa: BLE001
        return None
    for line in out.splitlines():
        if "W /" in line:
            m = re.search(r"(\d+)%", line)
            if m:
                return int(m.group(1))
    return None


def compute_tenants() -> list[tuple[int, str]]:
    """Other processes holding a compute context, excluding this one."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=True).stdout
    except Exception:                                              # noqa: BLE001
        return []
    tenants = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) != os.getpid():
            tenants.append((int(parts[0]), Path(parts[1]).name))
    return tenants


# --------------------------------------------------------------------------
# model rebuild
# --------------------------------------------------------------------------

def rebuild(run_dir: Path, device) -> tuple[torch.nn.Module, int]:
    """
    Rebuild the architecture from config.yaml and load its trained weights.

    Only keys that are genuinely ModelConfig fields are forwarded. Passing the
    whole dict raises on unknown keys; silently dropping real ones builds a
    *different* architecture that still loads with strict=False.
    """
    cfg_d = yaml.safe_load((run_dir / "config.yaml").read_text())
    m = dict(cfg_d["model"])
    fields = {f.name for f in dataclasses.fields(ModelConfig)}
    dropped = sorted(set(m) - fields - {"extra"})
    kwargs = {k: v for k, v in m.items() if k in fields and k != "extra"}
    if "extra" in m and isinstance(m["extra"], dict):
        kwargs["extra"] = m["extra"]
    model = build_model(ModelConfig(**kwargs))

    ckpt = torch.load(run_dir / "checkpoint.pt", map_location="cpu",
                      weights_only=False)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(
            f"{run_dir.name}: {len(missing)} weight(s) missing after rebuild - "
            f"config.yaml does not describe the trained architecture. "
            f"Dropped config keys: {dropped or 'none'}. First missing: "
            f"{list(missing)[:3]}")
    return model.to(device).eval(), int(m.get("img_size", 224))


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------

def time_block(model, sample, device, iters: int, amp: bool) -> np.ndarray:
    """One block of synchronised forward passes, in milliseconds."""
    times = np.empty(iters, dtype=np.float64)
    ctx = (torch.autocast(device.type, dtype=torch.bfloat16)
           if amp else torch.autocast(device.type, enabled=False))
    with torch.no_grad(), ctx:
        for i in range(iters):
            t0 = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times[i] = (time.perf_counter() - t0) * 1000.0
    return times


def warm(model, sample, device, amp: bool) -> None:
    ctx = (torch.autocast(device.type, dtype=torch.bfloat16)
           if amp else torch.autocast(device.type, enabled=False))
    with torch.no_grad(), ctx:
        for _ in range(WARMUP):
            model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5,
                    help="interleaved passes over every variant")
    ap.add_argument("--fold", type=int, default=0,
                    help="which fold's checkpoint to rebuild (architecture is "
                         "identical across folds; this only picks a file)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", default=True,
                    help="bfloat16 autocast, matching how the models were trained")
    ap.add_argument("--fp32", dest="amp", action="store_false")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA device - latency numbers would not be comparable to the "
              "trained runs; refusing to write a misleading table")
        return 1
    device = torch.device("cuda")

    reg = pd.read_csv(REGISTRY_CSV)
    reg = reg[reg.dataset == "gastropath"]
    pairs = (reg[["model", "variant"]].drop_duplicates()
             .sort_values(["model", "variant"]).values.tolist())

    # -------------------------------------------------- machine state, before
    tenants_before = compute_tenants()
    util_before = gpu_util()
    exclusive_env = os.environ.get("GASTRO_GPU_EXCLUSIVE", "").lower() in (
        "1", "true", "yes")
    print(f"device      : {torch.cuda.get_device_name(device)}")
    print(f"gpu util    : {util_before}%")
    print(f"co-tenants  : {len(tenants_before)}"
          + (f"  ({', '.join(n for _, n in tenants_before)})" if tenants_before else ""))
    if tenants_before and not exclusive_env:
        print("  note: processes holding VRAM do not necessarily compute. The\n"
              "  interleaved design spreads any real contention across variants,\n"
              "  and between-trial spread below shows how much it moved things.")
    print()

    # -------------------------------------------------- load every model once
    models: dict[str, tuple] = {}
    for model_name, variant in pairs:
        run = RUNS_DIR / f"{model_name}__{variant}__gastropath__f{args.fold}__s{args.seed}"
        if not run.exists():
            print(f"  skip {variant}: no run at {run.name}")
            continue
        try:
            net, size = rebuild(run, device)
        except Exception as exc:                                   # noqa: BLE001
            print(f"  skip {variant}: {exc}")
            continue
        params = sum(p.numel() for p in net.parameters())
        models[variant] = (net, size, model_name, params)
        print(f"  loaded {variant:<16} {params/1e6:6.2f} M  {size}px")
    if not models:
        print("nothing to measure")
        return 1
    print()

    names = list(models)
    b1 = {n: torch.randn(1, 3, models[n][1], models[n][1], device=device)
          for n in names}
    bN = {n: torch.randn(THROUGHPUT_BATCH, 3, models[n][1], models[n][1],
                         device=device) for n in names}

    for n in names:
        warm(models[n][0], b1[n], device, args.amp)
        warm(models[n][0], bN[n], device, args.amp)

    # -------------------------------------------------- interleaved trials
    lat: dict[str, list[float]] = {n: [] for n in names}
    thr: dict[str, list[float]] = {n: [] for n in names}
    utils = []

    for trial in range(args.trials):
        # Rotate so no variant is always first: the first block after a pause
        # runs on a cooler, less contended device than the last.
        order = names[trial % len(names):] + names[:trial % len(names)]
        u = gpu_util()
        if u is not None:
            utils.append(u)
        print(f"trial {trial + 1}/{args.trials}  (gpu {u}%)  ", end="", flush=True)
        for n in order:
            net, _, _, _ = models[n]
            lat[n].append(float(np.median(time_block(net, b1[n], device,
                                                     ITERS, args.amp))))
            t = time_block(net, bN[n], device, THROUGHPUT_ITERS, args.amp)
            thr[n].append(THROUGHPUT_BATCH / (float(np.median(t)) / 1000.0))
        print("done")
    print()

    # -------------------------------------------------- assemble
    rows = []
    for n in names:
        _, size, model_name, params = models[n]
        trial_lat = np.asarray(lat[n])
        trial_thr = np.asarray(thr[n])
        rows.append({
            "variant": n,
            "model": model_name,
            "params_m": round(params / 1e6, 4),
            "img_size": size,
            "latency_ms": round(float(np.median(trial_lat)), 4),
            # Spread ACROSS trials, not within a block: this is the number that
            # says whether two variants are really different.
            "latency_trial_min_ms": round(float(trial_lat.min()), 4),
            "latency_trial_max_ms": round(float(trial_lat.max()), 4),
            "latency_trial_spread_pct": round(
                100.0 * float(np.ptp(trial_lat)) / float(np.median(trial_lat)), 2),
            "throughput_img_s": round(float(np.median(trial_thr)), 1),
            "throughput_trial_spread_pct": round(
                100.0 * float(np.ptp(trial_thr)) / float(np.median(trial_thr)), 2),
        })

    df = pd.DataFrame(rows).sort_values("latency_ms").reset_index(drop=True)

    tenants_after = compute_tenants()
    util_after = gpu_util()
    exclusive = exclusive_env or (not tenants_before and not tenants_after)

    meta = {
        "protocol": "interleaved round-robin, order rotated per trial",
        "trials": args.trials,
        "iters_per_trial": ITERS,
        "warmup_iters": WARMUP,
        "statistic": "median over trials of the per-trial median",
        "uncertainty": "min/max and spread are ACROSS trials, not within a block",
        "latency_batch_size": 1,
        "throughput_batch_size": THROUGHPUT_BATCH,
        "precision": "bfloat16 autocast" if args.amp else "float32",
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "gpu_exclusive": bool(exclusive),
        "gpu_exclusive_basis": ("GASTRO_GPU_EXCLUSIVE=1 asserted by operator"
                                if exclusive_env else
                                "nvidia-smi compute-apps empty before and after"
                                if exclusive else
                                f"{len(tenants_before)} co-tenant(s) present"),
        "co_tenants_before": [f"{p}:{n}" for p, n in tenants_before],
        "co_tenants_after": [f"{p}:{n}" for p, n in tenants_after],
        # Two utilisation figures, because they mean different things. The
        # baseline is read before this process touches the GPU and is the one
        # that says whether the co-tenants were actually computing. The in-trial
        # samples are read while this benchmark is saturating the device with
        # batch-32 blocks, so they run high by construction - a reader who saw
        # only those would conclude the machine was busy when it was us.
        "gpu_util_pct_baseline": util_before,
        "gpu_util_pct_during_trials": utils,
        "gpu_util_note": "during-trial samples include this benchmark's own load; "
                         "only the baseline reflects other processes",
        "max_trial_spread_pct": round(float(df.latency_trial_spread_pct.max()), 2),
    }

    df.to_csv(TAB / "T8_latency_remeasure.csv", index=False)
    (TAB / "T8_latency_remeasure.json").write_text(json.dumps(meta, indent=2))

    print(df.to_string(index=False))
    print()
    worst = float(df.latency_trial_spread_pct.max())
    print(f"largest between-trial spread: {worst:.1f} %")
    if worst > 10.0:
        print("  ABOVE 10 % - the device was not quiet. Differences smaller than\n"
              "  this spread are noise; stop other GPU work and re-run before\n"
              "  quoting the latency column.")
    else:
        print("  measurement is stable enough to quote, to within this spread.")

    # The claim T8 actually has to support: models with the same arithmetic
    # should time the same. If they still do not, the protocol has not fixed it.
    same = df[df.variant.isin(["swin_tiny", "dap_air", "dap", "air", "cdc"])]
    if len(same) >= 2:
        r = float(same.latency_ms.max() / same.latency_ms.min())
        print(f"\nsame-trunk family ({len(same)} variants) spans {r:.2f}x "
              f"({same.latency_ms.min():.2f} - {same.latency_ms.max():.2f} ms).")
        print("  These share the Swin-T trunk at identical GFLOPs, so this ratio\n"
              "  is a lower bound on the measurement's own error. It was 1.47x\n"
              "  under the original single-shot protocol.")

    print(f"\n-> {TAB / 'T8_latency_remeasure.csv'}")
    print("Now re-run: python Codes/src/viz/analysis_figures.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
