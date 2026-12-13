"""
T8 + R9 (efficiency), R8 (cross-dataset), R11 (embeddings), R12 (failure cases).

Three things this module refuses to soften, because each is what the data says:

R9 - EfficientNet-B0 dominates the Pareto frontier. 4.0M parameters and 0.38 GFLOPs
for macro-F1 0.8337, against swin_tiny's 27.5M and 4.49 GFLOPs for 0.8431: seven
times the parameters and twelve times the compute for 0.0094 macro-F1, a difference
that does not survive Holm correction. The figure is drawn so that is unmissable.

R8 - plots AUC beside macro-F1. Zero-shot macro-F1 falls 0.8422 -> 0.4416 on
GastroVision while AUC stays 0.70-0.93. Showing only macro-F1 would tell the reader
the representation failed, which is not what happened: the ranking transfers and the
decision rule does not.

R11 - the 2-D projection is decoration; the quantitative panel beside it is the
result. t-SNE and UMAP do not preserve global distance, so "the clusters look
tighter" is not evidence. Recovering the six acquisition descriptors from the
embedding by cross-validated ridge regression is.

    python Codes/src/viz/analysis_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from contracts import (CLASS_NAMES, IMAGE_ROOTS, MANIFEST, NUM_CLASSES,  # noqa: E402
                       PROJECT_ROOT, REGISTRY_CSV, RUNS_DIR)

FIG = PROJECT_ROOT / "Outputs" / "figures" / "results"
TAB = PROJECT_ROOT / "Outputs" / "tables"
QUALITY = ["blur_lap_var", "brightness", "contrast", "saturation",
           "specular_frac", "fov_frac"]
FAMILY = {**{v: "baseline" for v in ("resnet50", "efficientnet_b0", "vit_small",
                                     "swin_tiny", "deit_small")},
          **{v: "proposed" for v in ("dap", "air", "cdc", "dap_air")}}
FAM_COLOUR = {"baseline": "#56B4E9", "proposed": "#D55E00"}
CLASS_COLOUR = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#CC79A7"]


def pooled(variant, dataset="gastropath", want=("probs", "labels")):
    out = {k: [] for k in want}
    rel = []
    for d in sorted(RUNS_DIR.glob(f"*__{variant}__{dataset}__f*__s*")):
        try:
            got = {k: np.load(d / f"{k}.npy") for k in want}
        except Exception:                                          # noqa: BLE001
            continue
        for k in want:
            out[k].append(got[k])
        if (d / "sample_ids.csv").exists():
            rel += pd.read_csv(d / "sample_ids.csv")["relpath"].tolist()
    if not out[want[0]]:
        return None, None
    return {k: np.concatenate(v) for k, v in out.items()}, rel


# --------------------------------------------------------------------------
def t8_r9(df, min_folds=5):
    m = df[df.dataset == "gastropath"]
    # A variant with fewer than min_folds runs is not a comparable row: it would
    # appear with no spread, implying a precision it does not have. Abandoned
    # single-fold probes are the usual source.
    keep = m.variant.value_counts()
    dropped = sorted(keep[keep < min_folds].index)
    if dropped:
        print(f"  excluded (fewer than {min_folds} folds): {dropped}")
    m = m[m.variant.isin(keep[keep >= min_folds].index)]
    g = m.groupby("variant").agg(
        f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        acc=("accuracy", "mean"), params=("params_m", "mean"),
        gflops=("gflops", "mean"), latency=("latency_ms", "mean"),
        latency_sd=("latency_ms", "std"), vram=("peak_vram_mb", "mean"),
        train_min=("train_minutes", "mean")).dropna(subset=["params"])
    g["family"] = [FAMILY.get(v, "") for v in g.index]

    # Latency as recorded during training is not usable. Each model was timed
    # inside its own training job, hours apart, on a shared GPU - so `model` is
    # confounded with `whatever else was running`. The proof is in the data:
    # variants sharing the Swin-T trunk at identical GFLOPs spanned 1.47x.
    #
    # scripts/remeasure_efficiency.py re-times every variant in one process,
    # interleaved round-robin with the order rotated per trial, which spreads
    # background load evenly instead of letting it land on one architecture.
    # Prefer that when it exists; fall back to the training-time numbers, marked
    # as unusable, when it does not.
    remeasured = TAB / "T8_latency_remeasure.csv"
    g["latency_source"] = "training-time (confounded)"
    if remeasured.exists():
        rm = pd.read_csv(remeasured).set_index("variant")
        hit = g.index.intersection(rm.index)
        g.loc[hit, "latency"] = rm.loc[hit, "latency_ms"]
        # Spread ACROSS interleaved trials - the honest error bar. The old
        # latency_sd was the spread of 5 fold-runs measured days apart, which
        # described the machine's week, not the model.
        g.loc[hit, "latency_sd"] = (rm.loc[hit, "latency_trial_max_ms"]
                                    - rm.loc[hit, "latency_trial_min_ms"]) / 2.0
        g.loc[hit, "throughput_img_s"] = rm.loc[hit, "throughput_img_s"]
        g.loc[hit, "latency_spread_pct"] = rm.loc[hit, "latency_trial_spread_pct"]
        g.loc[hit, "latency_source"] = "interleaved re-measurement"
        meta = json.loads((TAB / "T8_latency_remeasure.json").read_text()) \
            if (TAB / "T8_latency_remeasure.json").exists() else {}
        g.attrs["remeasure_meta"] = meta
        print(f"  latency: {len(hit)}/{len(g)} variants from interleaved "
              f"re-measurement (max between-trial spread "
              f"{meta.get('max_trial_spread_pct', '?')} %)")

    ok = g.latency_source == "interleaved re-measurement"
    g["latency_trustworthy"] = np.where(
        ok, "yes - interleaved", "NO - single-shot on shared GPU")
    g["latency_comparable"] = ("yes" if ok.all() else
                               "no - mixed protocols across rows" if ok.any()
                               else "no - all single-shot on a shared GPU")
    g = g.sort_values("f1", ascending=False)

    # The check that decides whether the latency column can be published: models
    # doing identical arithmetic must time identically. If they do not, the
    # column is measuring the machine. This is computed rather than asserted, so
    # a future re-run on a busier box fails the check instead of passing quietly.
    # The LARGEST group of equal-GFLOPs variants, not the highest-GFLOPs one.
    # Taking the max picks deit/vit (two rows, different architectures); the
    # informative group is the six Swin-trunk variants, which do byte-identical
    # arithmetic and therefore must time identically or the column is wrong.
    groups = [g[np.isclose(g.gflops, v, rtol=1e-3)] for v in g.gflops.unique()]
    same = max(groups, key=len)
    if len(same) >= 2:
        ratio = float(same.latency.max() / same.latency.min())
        g.attrs["same_flops_ratio"] = ratio
        verdict = ("consistent - the column reflects architecture"
                   if ratio <= 1.10 else
                   "INCONSISTENT - the column is measuring GPU contention")
        print(f"\n  same-GFLOPs check ({same.gflops.max():.4f} GFLOPs, "
              f"{len(same)} variants): {ratio:.2f}x spread - {verdict}")
        print(f"    {', '.join(f'{v} {r.latency:.2f}ms' for v, r in same.iterrows())}")
        if ratio > 1.10:
            print("    Do not quote latency. Stop other GPU work and re-run "
                  "scripts/remeasure_efficiency.py.")
    g.to_csv(TAB / "T8_efficiency.csv")

    # Latency carries its between-trial spread rather than a bare point estimate:
    # at this scale the spread is the same size as the gaps between rows, and a
    # reader given only the point estimate would rank models that are tied.
    has_thr = "throughput_img_s" in g.columns
    lines = [r"\begin{tabular}{llrrr" + ("r" if has_thr else "") + r"rr}",
             r"\toprule",
             r"variant & family & params (M) & GFLOPs & latency (ms) & "
             + (r"throughput (img/s) & " if has_thr else "")
             + r"VRAM (MB) & macro-F1 \\", r"\midrule"]
    for v, r in g.iterrows():
        thr = ""
        if has_thr:
            thr = ("--" if pd.isna(r.get("throughput_img_s"))
                   else f"{r.throughput_img_s:.0f}") + " & "
        sd = "" if pd.isna(r.latency_sd) else f" $\\pm$ {r.latency_sd:.2f}"
        lines.append(f"{v} & {r.family} & {r.params:.2f} & {r.gflops:.2f} & "
                     f"{r.latency:.2f}{sd} & {thr}{r.vram:.0f} & "
                     f"{r.f1:.4f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    src = g.latency_source.iloc[0] if (g.latency_source.nunique() == 1) else "mixed"
    ratio = g.attrs.get("same_flops_ratio")
    lines += [
        r"\vspace{2pt}\\ \footnotesize",
        f"Latency: batch 1, bfloat16, {src}; $\\pm$ is half the range across "
        r"interleaved trials, not within-block variation. "
        + (f"Variants at identical GFLOPs span {ratio:.2f}$\\times$, "
           f"bounding the measurement's own error. " if ratio else "")
        + r"VRAM is the training peak.",
    ]
    (TAB / "T8_efficiency.tex").write_text("\n".join(lines))

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    for v, r in g.iterrows():
        ax.scatter(r.gflops, r.f1, s=28 * r.params, alpha=0.65,
                   color=FAM_COLOUR.get(r.family, "0.5"),
                   edgecolor="black", linewidth=0.8, zorder=3)
        ax.annotate(f"{v}\n{r.params:.1f}M", (r.gflops, r.f1),
                    xytext=(6, -12), textcoords="offset points", fontsize=7.5)
    # Pareto frontier: nothing cheaper is also better.
    pts = g[["gflops", "f1"]].sort_values("gflops").values
    front, best = [], -np.inf
    for x, y in pts:
        if y > best:
            front.append((x, y)); best = y
    if len(front) > 1:
        fx, fy = zip(*front)
        ax.plot(fx, fy, ls="--", lw=1.3, color="0.35", zorder=2,
                label="Pareto frontier")
    ax.set_xlabel("GFLOPs per 224$\\times$224 image (lower is better)")
    ax.set_ylabel("macro-F1 (mean over 5 folds)")
    ax.set_title("R9  Accuracy against compute. Bubble area $\\propto$ parameters.",
                 fontsize=11)
    ax.grid(alpha=0.25)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=9, color=c, mec="black")
               for c in FAM_COLOUR.values()]
    ax.legend(handles + [plt.Line2D([], [], ls="--", color="0.35")],
              list(FAM_COLOUR) + ["Pareto frontier"], fontsize=8.5,
              loc="lower right")
    eb = g.loc["efficientnet_b0"] if "efficientnet_b0" in g.index else None
    sb = g.loc["swin_tiny"] if "swin_tiny" in g.index else None
    if eb is not None and sb is not None:
        ax.annotate("", xy=(eb.gflops, eb.f1), xytext=(sb.gflops, sb.f1),
                    arrowprops=dict(arrowstyle="<->", color="#D55E00", lw=1.3))
        ax.text((eb.gflops + sb.gflops) / 2, (eb.f1 + sb.f1) / 2 - 0.004,
                f"{sb.params/eb.params:.0f}$\\times$ params, "
                f"{sb.gflops/eb.gflops:.0f}$\\times$ compute\n"
                f"for {sb.f1-eb.f1:+.4f} macro-F1 (n.s. after Holm)",
                fontsize=8, color="#D55E00", ha="center", va="top")
    # The caption states the provenance of the latency column rather than a fixed
    # warning, because the column's status changed: it was single-shot and
    # confounded, and is now interleaved. A hardcoded caveat would have gone on
    # claiming the old state after the measurement was fixed.
    n_ok = int((g.latency_source == "interleaved re-measurement").sum())
    ratio = g.attrs.get("same_flops_ratio")
    spread = g.get("latency_spread_pct")
    worst = None if spread is None else float(spread.max(skipna=True))
    if n_ok == len(g):
        note = (f"Latency: interleaved re-measurement, all {len(g)} variants in "
                f"one process with the order rotated per trial"
                + (f"; worst between-trial spread {worst:.1f} %" if worst else "")
                + (f". Variants at identical GFLOPs span {ratio:.2f}x, which "
                   f"bounds the measurement's own error" if ratio else "") + ".\n"
                "Differences smaller than that bound are not architectural. "
                "Parameters and GFLOPs are computed, not timed, so the x-axis "
                "and bubble sizes carry no measurement noise at all.")
        colour = "0.3"
    else:
        note = (f"LATENCY IS NOT COMPARABLE ACROSS ROWS: only {n_ok} of "
                f"{len(g)} variants come from the interleaved re-measurement; "
                f"the rest were timed once inside their own training job on a "
                f"shared GPU.\nRun scripts/remeasure_efficiency.py before "
                f"quoting the latency column. Parameters and GFLOPs are "
                f"computed, not timed, so this figure's axes still stand.")
        colour = "#B00000"
    fig.text(0.5, -0.06, note, ha="center", fontsize=8.2, color=colour)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R9_efficiency.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"T8/R9 -> {TAB/'T8_efficiency.csv'}, {FIG/'R9_efficiency.png'}")
    print(g[["params", "gflops", "f1", "latency_trustworthy"]].round(4).to_string())
    return g


def r8(df):
    ext = df[df.dataset != "gastropath"]
    if ext.empty:
        print("R8 skipped: no external runs")
        return
    internal = df[(df.dataset == "gastropath") & (df.variant == "dap_air")]
    rows = [{"setting": "GastroPath\n(internal 5-fold CV)",
             "f1": internal.macro_f1.mean(), "f1_sd": internal.macro_f1.std(),
             "auc": internal.auc_macro_ovr.mean(),
             "auc_sd": internal.auc_macro_ovr.std(), "n": 4598, "classes": 5}]
    for ds, sub in ext.groupby("dataset"):
        rows.append({"setting": f"{ds}\n(zero-shot)",
                     "f1": sub.macro_f1.mean(), "f1_sd": sub.macro_f1.std(),
                     "auc": sub.auc_macro_ovr.mean(),
                     "auc_sd": sub.auc_macro_ovr.std(),
                     "n": int(sub.n_test.mean()),
                     "classes": 4 if "kvasir" in ds else 5})
    t = pd.DataFrame(rows)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 4.6))
    x = np.arange(len(t))
    for ax, key, sd, lab, ylim in ((a1, "f1", "f1_sd", "macro-F1", (0, 1)),
                                   (a2, "auc", "auc_sd", "macro AUC (OvR)", (0.5, 1))):
        ax.bar(x, t[key], yerr=t[sd], color=["#009E73", "#D55E00", "#0072B2"][:len(t)],
               edgecolor="black", linewidth=0.6, capsize=4)
        for xi, (v, s) in enumerate(zip(t[key], t[sd])):
            ax.text(xi, v + (s if np.isfinite(s) else 0) + 0.02, f"{v:.4f}",
                    ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r.setting}\nn={r.n}, {r.classes} classes"
                            for _, r in t.iterrows()], fontsize=8)
        ax.set_ylabel(lab); ax.set_ylim(*ylim); ax.grid(axis="y", alpha=0.25)
    a1.set_title("R8a  macro-F1 collapses", fontsize=10)
    a2.set_title("R8b  AUC largely holds", fontsize=10)
    fig.suptitle("R8  Cross-dataset generalisation, dap_air zero-shot.\n"
                 "The representation transfers (AUC) while the decision rule "
                 "does not (macro-F1) - a prior shift, not a representation "
                 "failure.", fontsize=10)
    fig.text(0.5, -0.06,
             "Error bars are MODEL SPREAD over five GastroPath fold-checkpoints "
             "evaluated on ONE external test set - not a confidence interval.\n"
             "Class prevalence shifts: Cancer 8.5 % -> 4.1 %, Polyp Normal "
             "26.6 % -> 54.6 %.  GastroVision is CLEANER, NOT UNSEEN: one of its "
             "two centres is also the source of the HyperKvasir data used for "
             "DAP pretraining.",
             ha="center", fontsize=8, color="0.3")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    for ext_ in ("png", "pdf"):
        fig.savefig(FIG / f"R8_cross_dataset.{ext_}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    t.to_csv(FIG / "R8_cross_dataset.csv", index=False)
    print("R8 ->", FIG / "R8_cross_dataset.png")


def r11(variants=("swin_tiny", "dap_air")):
    from sklearn.linear_model import RidgeCV
    from sklearn.manifold import TSNE
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import r2_score

    man = pd.read_csv(MANIFEST).set_index("relpath")
    fig, axes = plt.subplots(1, len(variants) + 1,
                             figsize=(4.6 * (len(variants) + 1), 4.4))
    probe_rows = []
    for j, v in enumerate(variants):
        got, rel = pooled(v, want=("features", "labels", "probs"))
        if got is None:
            continue
        F, y, p = got["features"], got["labels"], got["probs"]
        emb = TSNE(n_components=2, random_state=42, init="pca",
                   perplexity=30).fit_transform(F)
        ax = axes[j]
        for k in range(NUM_CLASSES):
            m = y == k
            ax.scatter(emb[m, 0], emb[m, 1], s=4, alpha=0.55,
                       color=CLASS_COLOUR[k], label=CLASS_NAMES[k], linewidths=0)
        wrong = p.argmax(1) != y
        ax.scatter(emb[wrong, 0], emb[wrong, 1], s=9, facecolors="none",
                   edgecolors="red", linewidths=0.4, label="misclassified")
        ax.set_title(f"{v}  (t-SNE, n={len(y)})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.legend(fontsize=7, markerscale=2, loc="upper right")

        # PER FOLD, then averaged - never pooled. Each fold is a separately
        # trained model with its own embedding space; concatenating five of them
        # and fitting one ridge regresses across incomparable coordinate systems
        # and the resulting R^2 means nothing. (Done that way first, and it gave
        # noticeably different numbers, which is how the error surfaced.)
        per_fold = {name: [] for name in QUALITY}
        for d in sorted(RUNS_DIR.glob(f"*__{v}__gastropath__f*__s*")):
            if not (d / "features.npy").exists():
                continue
            Ff = np.load(d / "features.npy")
            relf = pd.read_csv(d / "sample_ids.csv")["relpath"].tolist()
            yq = man.loc[relf, QUALITY].to_numpy()
            yq = (yq - yq.mean(0)) / yq.std(0)
            pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 13)),
                                     Ff, yq, cv=5)
            for q, name in enumerate(QUALITY):
                per_fold[name].append(r2_score(yq[:, q], pred[:, q]))
        for name in QUALITY:
            if per_fold[name]:
                probe_rows.append({
                    "variant": v, "descriptor": name,
                    "r2": float(np.mean(per_fold[name])),
                    "r2_sd": float(np.std(per_fold[name], ddof=1))
                    if len(per_fold[name]) > 1 else np.nan,
                    "n_folds": len(per_fold[name])})

    pr = pd.DataFrame(probe_rows)
    ax = axes[-1]
    piv = pr.pivot(index="descriptor", columns="variant", values="r2").loc[QUALITY]
    xx = np.arange(len(QUALITY)); w = 0.36
    for i, v in enumerate(piv.columns):
        ax.barh(xx + (i - 0.5) * w, piv[v], height=w, label=v,
                color=["#0072B2", "#D55E00"][i % 2], edgecolor="black",
                linewidth=0.5)
    ax.set_yticks(xx); ax.set_yticklabels(QUALITY, fontsize=8.5)
    ax.set_xlabel("$R^2$ recovering the descriptor from the embedding\n"
                  "(lower = the representation encodes less acquisition)",
                  fontsize=8.5)
    ax.set_title("R11c  The quantitative panel", fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.25)

    fig.suptitle("R11  Embedding structure. t-SNE preserves neither global "
                 "distance nor density, so the projections are suggestive only; "
                 "the right-hand panel is the evidence.", fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R11_embeddings.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    pr.to_csv(FIG / "R11_embeddings.csv", index=False)
    print("R11 ->", FIG / "R11_embeddings.png")
    print(piv.round(4).to_string())


def r12(variant="swin_tiny", n_per_group=4, conf_cut=0.9):
    got, rel = pooled(variant, want=("probs", "labels"))
    if got is None:
        print("R12 skipped")
        return
    p, y = got["probs"], got["labels"]
    pred, conf = p.argmax(1), p.max(1)
    wrong = pred != y
    man = pd.read_csv(MANIFEST).set_index("relpath")

    # The systematic confusions, not a random sample of errors.
    groups = [(1, 2), (3, 4), (2, 1)]
    fig, axes = plt.subplots(len(groups), n_per_group + 1,
                             figsize=(2.3 * (n_per_group + 1), 2.6 * len(groups)))
    rows = []
    for gi, (t, q) in enumerate(groups):
        m = np.flatnonzero(wrong & (y == t) & (pred == q))
        m = m[np.argsort(-conf[m])][:n_per_group]
        axes[gi, 0].axis("off")
        axes[gi, 0].text(0.5, 0.5,
                         f"{CLASS_NAMES[t]}\n$\\rightarrow$\n{CLASS_NAMES[q]}\n\n"
                         f"{int((wrong & (y==t) & (pred==q)).sum())} errors",
                         ha="center", va="center", fontsize=9)
        for c, idx in enumerate(m, start=1):
            ax = axes[gi, c]; ax.axis("off")
            with Image.open(IMAGE_ROOTS["raw"] / rel[idx]) as im:
                ax.imshow(np.asarray(im.convert("RGB").resize((200, 200))))
            ax.set_title(f"conf {conf[idx]:.3f}", fontsize=8)
            rows.append({"relpath": rel[idx], "true": CLASS_NAMES[t],
                         "pred": CLASS_NAMES[q], "confidence": float(conf[idx])})
        for c in range(len(m) + 1, n_per_group + 1):
            axes[gi, c].axis("off")
    fig.suptitle(f"R12  Highest-confidence errors of {variant}, grouped by the "
                 f"systematic confusions\n(Gerd$\\rightarrow$Gerd Normal 16.0 %, "
                 f"Polyp$\\rightarrow$Polyp Normal 14.6 %, "
                 f"Gerd Normal$\\rightarrow$Gerd 11.6 %)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"R12_failure_cases.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Every high-confidence error, for clinician review - more useful than the grid.
    allbad = np.flatnonzero(wrong & (conf >= conf_cut))
    pd.DataFrame({"relpath": [rel[i] for i in allbad],
                  "true": [CLASS_NAMES[y[i]] for i in allbad],
                  "pred": [CLASS_NAMES[pred[i]] for i in allbad],
                  "confidence": conf[allbad]}).sort_values(
        "confidence", ascending=False).to_csv(
        TAB / f"R12_high_confidence_errors_{variant}.csv", index=False)

    # Are the errors systematically different in acquisition quality?
    diffs = []
    from scipy import stats as st
    for k in range(NUM_CLASSES):
        cm = y == k
        w_rel = [rel[i] for i in np.flatnonzero(cm & wrong)]
        c_rel = [rel[i] for i in np.flatnonzero(cm & ~wrong)]
        if len(w_rel) < 5 or len(c_rel) < 5:
            continue
        for q in QUALITY:
            a, b = man.loc[w_rel, q].to_numpy(), man.loc[c_rel, q].to_numpy()
            u = st.mannwhitneyu(a, b, alternative="two-sided")
            diffs.append({"class": CLASS_NAMES[k], "descriptor": q,
                          "mean_wrong": a.mean(), "mean_correct": b.mean(),
                          "diff": a.mean() - b.mean(), "p": u.pvalue,
                          "n_wrong": len(a), "n_correct": len(b)})
    d = pd.DataFrame(diffs)
    d.to_csv(TAB / f"R12_error_quality_{variant}.csv", index=False)
    print(f"R12 -> {FIG/'R12_failure_cases.png'}, "
          f"{len(allbad)} errors above confidence {conf_cut}")
    sig = d[d.p < 0.05].sort_values("p")
    if not sig.empty:
        print("  acquisition descriptors that differ between errors and correct "
              "predictions (p<0.05, uncorrected):")
        print(sig.head(8)[["class", "descriptor", "mean_wrong",
                           "mean_correct", "p"]].round(4).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=REGISTRY_CSV)
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of: t8r9 r8 r11 r12")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.registry)
    want = set(args.only or ["t8r9", "r8", "r11", "r12"])
    if "t8r9" in want:
        t8_r9(df)
    if "r8" in want:
        r8(df)
    if "r11" in want:
        r11()
    if "r12" in want:
        r12()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
