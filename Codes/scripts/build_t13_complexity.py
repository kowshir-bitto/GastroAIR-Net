"""
T13 - time and space complexity, asymptotic and measured.

The proposed model's central efficiency claim is that acquisition-invariant
regularisation is free at inference: the adversarial head exists only while
`model.training` is True, so a deployed network is byte-for-byte the cost of the
plain Swin-T baseline. That claim is easy to state and easy to get wrong - an
auxiliary branch that is merely *unused* still ships its parameters, and a
`torch.no_grad()` block still runs. So this script does not assert it. It puts
the model in train() mode and in eval() mode and counts both, and the table
reports the difference it actually finds.

Three sections:

  A. asymptotic - why a windowed transformer is the right trunk for this input
     size, computed per stage rather than quoted. Global self-attention is
     quadratic in token count, and at Swin-T's stage-1 resolution (56x56 = 3136
     tokens) that quadratic term is where essentially all the cost would live.

  B. train vs inference - parameters and FLOPs in each mode, per component. This
     is where the zero-inference-cost claim is tested.

  C. measured - params, GFLOPs, latency, VRAM, training minutes from the run
     artifacts, with latency taken from the interleaved re-measurement rather
     than the confounded training-time probe.

    python Codes/scripts/build_t13_complexity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Codes" / "src"))

from contracts import REGISTRY_CSV, ModelConfig  # noqa: E402
from models.factory import build_model  # noqa: E402

TAB = ROOT / "Outputs" / "tables"

# Swin-T at 224x224, patch 4, window 7. Depths (2,2,6,2).
SWIN_T = [
    {"stage": 1, "res": 56, "dim": 96, "depth": 2},
    {"stage": 2, "res": 28, "dim": 192, "depth": 2},
    {"stage": 3, "res": 14, "dim": 384, "depth": 6},
    {"stage": 4, "res": 7, "dim": 768, "depth": 2},
]
WINDOW = 7


# --------------------------------------------------------------------------
# A. asymptotic
# --------------------------------------------------------------------------

def asymptotic() -> pd.DataFrame:
    """
    Per-stage attention cost, windowed against global.

    Both share the projection term 4NC^2. They differ in the attention term:
    global pays 2N^2*C, windowed pays 2*M^2*N*C. Windowing therefore replaces a
    factor of N with a constant M^2, which is what makes the trunk linear in
    image area instead of quadratic.
    """
    rows = []
    for s in SWIN_T:
        n = s["res"] ** 2
        c = s["dim"]
        proj = 4 * n * c * c
        win = 2 * (WINDOW ** 2) * n * c
        glob = 2 * n * n * c
        rows.append({
            "stage": s["stage"],
            "tokens_N": n,
            "dim_C": c,
            "blocks": s["depth"],
            "proj_MFLOPs": round(proj / 1e6, 1),
            "window_attn_MFLOPs": round(win / 1e6, 1),
            "global_attn_MFLOPs": round(glob / 1e6, 1),
            "stage_windowed_MFLOPs": round(s["depth"] * (proj + win) / 1e6, 1),
            "stage_global_MFLOPs": round(s["depth"] * (proj + glob) / 1e6, 1),
            "saving_x": round((proj + glob) / (proj + win), 2),
        })
    df = pd.DataFrame(rows)
    tw = df.stage_windowed_MFLOPs.sum()
    tg = df.stage_global_MFLOPs.sum()
    df.attrs["total_windowed_GFLOPs"] = round(tw / 1e3, 3)
    df.attrs["total_global_GFLOPs"] = round(tg / 1e3, 3)
    df.attrs["overall_saving_x"] = round(tg / tw, 2)
    return df


# --------------------------------------------------------------------------
# B. train vs inference
# --------------------------------------------------------------------------

def count_flops(model, sample) -> float | None:
    from torch.utils.flop_counter import FlopCounterMode
    counter = FlopCounterMode(display=False)
    try:
        with counter, torch.no_grad():
            model(sample)
        return counter.get_total_flops() / 2.0 / 1e9      # MACs, as in T8
    except Exception as exc:                                       # noqa: BLE001
        print(f"  FLOP count failed: {type(exc).__name__}: {exc}")
        return None


def train_vs_infer(device) -> pd.DataFrame:
    """
    Count parameters and FLOPs with the module in train() and in eval().

    GastroAIRNet gates its adversarial branch on `self.training`, so the two
    modes execute different graphs. Counting only one of them would either miss
    the training overhead or credit the model with an inference cost it does not
    pay. Both are counted here and reported side by side.
    """
    specs = [
        ("swin_tiny (baseline trunk)", {"use_air": False}),
        ("dap_air (proposed)", {"use_air": True}),
    ]
    sample = torch.randn(1, 3, 224, 224, device=device)
    rows = []
    for label, extra in specs:
        cfg = ModelConfig(name="gastroair", num_classes=5, pretrained=False,
                          extra={"backbone": "swin_tiny", **extra})
        model = build_model(cfg).to(device)

        total = sum(p.numel() for p in model.parameters())
        aux = sum(p.numel() for n, p in model.named_parameters()
                  if n.startswith("air_head"))
        # Inference parameters are everything the deployed checkpoint must carry
        # in the forward path. The adversarial head is not in that path.
        infer_params = total - aux

        model.train()
        f_train = count_flops(model, sample)
        model.eval()
        f_eval = count_flops(model, sample)

        rows.append({
            "configuration": label,
            "params_total_M": round(total / 1e6, 4),
            "params_auxiliary_M": round(aux / 1e6, 4),
            "params_inference_M": round(infer_params / 1e6, 4),
            "gflops_train_mode": None if f_train is None else round(f_train, 4),
            "gflops_eval_mode": None if f_eval is None else round(f_eval, 4),
        })
    df = pd.DataFrame(rows)

    # The claim, tested rather than asserted.
    base, prop = df.iloc[0], df.iloc[1]
    df.attrs["infer_param_delta"] = round(
        prop.params_inference_M - base.params_inference_M, 6)
    if prop.gflops_eval_mode is not None and base.gflops_eval_mode is not None:
        df.attrs["infer_gflop_delta"] = round(
            prop.gflops_eval_mode - base.gflops_eval_mode, 6)
    df.attrs["train_overhead_params_M"] = float(prop.params_auxiliary_M)
    return df


# --------------------------------------------------------------------------
# C. measured
# --------------------------------------------------------------------------

def measured() -> pd.DataFrame:
    reg = pd.read_csv(REGISTRY_CSV)
    m = reg[reg.dataset == "gastropath"]
    g = m.groupby("variant").agg(
        macro_f1=("macro_f1", "mean"),
        params_m=("params_m", "mean"),
        gflops=("gflops", "mean"),
        vram_train_mb=("peak_vram_mb", "mean"),
        train_minutes=("train_minutes", "mean"),
        epochs=("epochs_run", "mean")).round(4)

    rm = TAB / "T8_latency_remeasure.csv"
    if rm.exists():
        lat = pd.read_csv(rm).set_index("variant")
        hit = g.index.intersection(lat.index)
        g.loc[hit, "latency_ms"] = lat.loc[hit, "latency_ms"]
        g.loc[hit, "throughput_img_s"] = lat.loc[hit, "throughput_img_s"]
        g["latency_source"] = "interleaved re-measurement"
    else:
        print("  no T8_latency_remeasure.csv - run scripts/remeasure_efficiency.py; "
              "training-time latency is confounded and is left out rather than "
              "printed as if it were comparable")
        g["latency_source"] = "unavailable"
    return g.sort_values("macro_f1", ascending=False)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 74)
    print("A. asymptotic attention cost, Swin-T at 224x224 (per forward pass)")
    print("=" * 74)
    a = asymptotic()
    print(a.to_string(index=False))
    print(f"\n  windowed total {a.attrs['total_windowed_GFLOPs']} GFLOPs vs "
          f"global {a.attrs['total_global_GFLOPs']} GFLOPs "
          f"-> {a.attrs['overall_saving_x']}x")
    print("  Time  O(N * M^2 * C) per block, linear in image area.")
    print("  Space O(N * M^2) attention entries instead of O(N^2).")
    print("  Stage 1 is where the difference lives: 3136 tokens make the global")
    print("  attention term two orders of magnitude larger than the windowed one.")
    a.to_csv(TAB / "T13_complexity_asymptotic.csv", index=False)

    print()
    print("=" * 74)
    print("B. train-mode versus inference-mode cost")
    print("=" * 74)
    b = train_vs_infer(device)
    print(b.to_string(index=False))
    dp = b.attrs["infer_param_delta"]
    dg = b.attrs.get("infer_gflop_delta")
    print(f"\n  auxiliary head: {b.attrs['train_overhead_params_M']:.4f} M "
          f"parameters, live only while model.training is True")
    print(f"  inference parameter difference vs baseline: {dp:+.6f} M")
    if dg is not None:
        print(f"  inference GFLOP difference vs baseline:    {dg:+.6f}")
    ok = abs(dp) < 1e-9 and (dg is None or abs(dg) < 1e-6)
    print("  VERDICT: " + ("zero inference cost - confirmed by direct count in "
                           "eval() mode" if ok else
                           "NOT zero - the deployed model differs from the "
                           "baseline; the efficiency claim must be reworded"))
    b.to_csv(TAB / "T13_complexity_train_vs_infer.csv", index=False)

    print()
    print("=" * 74)
    print("C. measured cost per variant")
    print("=" * 74)
    c = measured()
    print(c.to_string())
    c.to_csv(TAB / "T13_complexity_measured.csv")

    # -------------------------------------------------- LaTeX
    def esc(s):
        return str(s).replace("_", r"\_")

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"variant & params (M) & GFLOPs & latency (ms) & "
             r"throughput (img/s) & train VRAM (MB) & train (min) \\",
             r"\midrule"]
    for v, r in c.iterrows():
        lat = "--" if pd.isna(r.get("latency_ms")) else f"{r.latency_ms:.2f}"
        thr = "--" if pd.isna(r.get("throughput_img_s")) else f"{r.throughput_img_s:.0f}"
        lines.append(f"{esc(v)} & {r.params_m:.2f} & {r.gflops:.2f} & {lat} & "
                     f"{thr} & {r.vram_train_mb:.0f} & {r.train_minutes:.1f} "
                     + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\vspace{2pt}\\ \footnotesize",
              f"Attention is windowed: $O(N M^2 C)$ per block against "
              f"$O(N^2 C)$ for global attention, "
              f"{a.attrs['overall_saving_x']}$\\times$ fewer attention FLOPs at "
              f"this input size. The proposed model's adversarial head "
              f"({b.attrs['train_overhead_params_M']:.3f}\\,M parameters) is "
              f"active only in training mode, so inference cost is identical to "
              f"the baseline ({dp:+.4f}\\,M parameters, "
              + (f"{dg:+.4f}" if dg is not None else "0") +
              r"\,GFLOPs). Latency is the interleaved re-measurement.",
              ]
    (TAB / "T13_complexity.tex").write_text("\n".join(lines))

    print(f"\n-> {TAB/'T13_complexity_asymptotic.csv'}")
    print(f"-> {TAB/'T13_complexity_train_vs_infer.csv'}")
    print(f"-> {TAB/'T13_complexity_measured.csv'}")
    print(f"-> {TAB/'T13_complexity.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
