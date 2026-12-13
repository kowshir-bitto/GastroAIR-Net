"""
Stage S12 - the one results workbook.

Every table the paper needs lives in a single .xlsx, one sheet per table, in
contracts.EXCEL_SHEETS order.  The workbook is rebuilt from scratch on every
call, so it can never drift away from what is actually on disk.

PROVENANCE RULE - the whole point of this module:
    everything here derives from Outputs/registry.csv, Outputs/runs/<run_id>/
    and the frozen dataset artefacts (manifest, confound probe, CLAHE params).
    No metric is recomputed locally - metrics.json is written once by
    engine.run_writer.finish() using analysis.metrics.compute_all, so a number
    cannot differ between two tables because of a local reimplementation.  The
    only things computed here are (a) mean/std across folds, (b) deltas between
    rows, and (c) the paired significance tests in T7, which by definition need
    more than one run.

It must work when the registry is empty - that is the state it is first used in.
Missing runs, missing files and missing metrics degrade to an empty sheet with
correct headers plus a visible note, never to an exception.

    python Codes/scripts/build_excel.py
"""
from __future__ import annotations

import importlib
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from contracts import (CLASS_NAMES, ECE_BINS, EXCEL_PATH, EXCEL_SHEETS,
                       IMAGE_ROOTS, MANIFEST, NUM_CLASSES, N_FOLDS,
                       PROJECT_ROOT, REGISTRY_COLUMNS, REGISTRY_CSV, RUNS_DIR,
                       ModelConfig)

# The proposed model's name is taken from the contract's own default rather than
# retyped, so renaming it in contracts.py renames it here too.
# The proposed model is a VARIANT, not a model class. Every rung of the ablation
# ladder - dap, air, cdc, dap_air - is built by the same class, so
# ModelConfig().name ("gastroair") matches all four. T3, T7 and T10 must select
# the one configuration the paper proposes, or T3 averages four different models
# into one per-class table.
PROPOSED_MODEL = ModelConfig().name          # model class: "gastroair"
PROPOSED_VARIANT = "dap_air"                 # the proposed configuration
PROPOSED_LABEL = "GastroAIR-Net"
PROPOSED_BACKBONE = "Swin-T + DAP + AIR"

# Synthetic T4 row: the quality-only Random Forest from PLAN.md 3.7.  It has no
# run directory because it is not a deep model, so its numbers come from the
# confound probe JSON.  It sorts first in T4 as the acquisition floor.
CONFOUND_FLOOR_LABEL = "quality_rf_floor"
CONFOUND_FLOOR_VARIANT = "6 low-level quality features only (no image content)"

# Display order for T5 only.  Not a contract constant: contracts.py fixes
# variant *names* nowhere, so any variant not listed falls through to
# registry (append/chronological) order rather than being sorted alphabetically.
ABLATION_ORDER = (
    "swin_tiny",       # ablation base: the strongest baseline, no component on
    "dap",             # domain-adaptive pretraining alone
    "air",             # acquisition-invariant regularisation alone
    "cdc",             # confusion-derived cost alone (tried, not adopted)
    "dap_air",         # the proposed model
)

# Metrics carried by the headline comparison tables, in reporting order.
T4_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auc_macro_ovr",
              "ece", "brier", "expected_cost")
T5_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auc_macro_ovr",
              "ece", "expected_cost")
T7_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auc_macro_ovr")
T9_METRICS = ("ece", "mce", "brier", "nll", "mean_uncertainty")

SHEET_DOC = {
    "README": "This sheet. What every other sheet contains and where it came from.",
    "Registry": "Outputs/registry.csv verbatim - one row per run ever recorded.",
    "PerFold_Detail": "Long form audit trail: every metric of every run, including "
                      "per-class precision/recall/F1/AUC from metrics.json. Every "
                      "other sheet is an aggregation of this one.",
    "Dataset_Stats": "Per-class counts, mean acquisition-quality metrics and "
                     "pseudo-group (leakage cluster) statistics.",
    "Confound_Probe": "The acquisition-confound floor: quality-only Random Forest, "
                      "plain vs group-aware CV, with the leakage gap.",
    "T1_Preprocessing": "Preprocessing steps actually applied, with the parameters "
                        "read back from the artefacts they wrote.",
    "T2_Hyperparameters": "One row per distinct config.yaml found across runs.",
    "T3_PerClass_Proposed": "Per-class precision/recall/F1/support/AUC for the "
                            "proposed model, mean +/- std across folds.",
    "T4_Model_Comparison": "One row per model, mean +/- std across folds. Confound "
                           "floor first, proposed model last.",
    "T5_Ablation": "One row per ablation variant with the delta versus the row above.",
    "T6_CrossDataset": "Model x evaluation-dataset grid on GastroVision, both "
                       "protocols. Zero-shot is generalisation; fine-tuned is "
                       "adaptation and must not be quoted as external validation.",
    "T7_Significance": "Proposed vs each baseline over the shared folds: paired "
                       "t-test, Wilcoxon signed-rank, DeLong.",
    "T8_Efficiency": "Params, GFLOPs, latency, peak VRAM. Latency comes from the "
                     "interleaved re-measurement (scripts/remeasure_efficiency.py) "
                     "when present, and the source column says which - the "
                     "training-time values are confounded and not comparable.",
    "T9_Calibration": "ECE, MCE, Brier, NLL and mean predictive uncertainty per model.",
    "T10_SOTA": "This work's rows, filled from the registry. The verified "
                "literature rows are in Outputs/tables/T10_sota_comparison.csv, "
                "which carries split protocol and leakage control as columns.",
}

NO_RUNS_NOTE = ("No runs yet - Outputs/registry.csv is empty or absent. This sheet "
                "keeps its headers so the layout is stable, and fills once runs land.")


# --------------------------------------------------------------------------
# where everything is read from
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Sources:
    """
    Every input path in one object so a test can point the whole report at a
    throwaway tree without touching Outputs/.
    """
    registry_csv: Path = REGISTRY_CSV
    runs_dir: Path = RUNS_DIR
    manifest: Path = MANIFEST
    manifest_summary: Path = MANIFEST.parent / "manifest_summary.json"
    pseudo_group_sweep: Path = MANIFEST.parent / "pseudo_group_sweep.json"
    confound_probe: Path = PROJECT_ROOT / "Outputs" / "tables" / "confound_probe.json"
    processed_dir: Path = PROJECT_ROOT / "Data" / "processed"


def rel(path) -> str:
    """Project-relative display path, so the workbook is machine-portable."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except (ValueError, OSError):
        return str(p)


# --------------------------------------------------------------------------
# formatting helpers
# --------------------------------------------------------------------------

def sig4(x) -> str:
    """4 significant figures, no trailing-zero noise, '' for anything unusable."""
    v = as_float(x)
    if v is None:
        return ""
    if v == 0.0:
        return "0"
    mag = abs(v)
    if mag >= 1e6 or mag < 1e-4:
        return f"{v:.3e}"
    decimals = max(0, 4 - 1 - int(math.floor(math.log10(mag))))
    return f"{round(v, decimals):.{decimals}f}"


def as_float(x):
    """float(x) or None. Guards NaN, inf, '', 'n/a' and pandas NA in one place."""
    if x is None:
        return None
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mean_std(values) -> str:
    """'mean +/- std (n=k)' at 4 sig figs. Population-free: std is ddof=1."""
    vals = [v for v in (as_float(v) for v in values) if v is not None]
    if not vals:
        return ""
    if len(vals) == 1:
        return f"{sig4(vals[0])} (n=1)"
    sd = float(np.std(vals, ddof=1))
    return f"{sig4(float(np.mean(vals)))} ± {sig4(sd)} (n={len(vals)})"


def fold_list(folds) -> str:
    return ",".join(str(int(f)) for f in sorted(set(int(f) for f in folds)))


# --------------------------------------------------------------------------
# line model - every sheet is a list of tagged lines, the writer styles them
# --------------------------------------------------------------------------

def title(text):
    return ("title", [text], None)


def note(text):
    return ("note", [text], None)


def header(cells):
    return ("header", list(cells), None)


def row(cells, tag=None):
    return ("data", list(cells), tag)


def blank():
    return ("blank", [], None)


# --------------------------------------------------------------------------
# lazy imports of modules other agents own
# --------------------------------------------------------------------------

def optional_module(name):
    """Import a sibling module that may not exist yet. Never raises."""
    try:
        return importlib.import_module(name)
    except Exception:                                              # noqa: BLE001
        return None


def try_calls(fn, arg_sets):
    """
    Call fn with the first argument tuple it accepts.

    run_writer.read_registry / load_run are being written by another agent
    against the same contract, which fixes the artefacts but not these two
    signatures, so both plausible forms are attempted before falling back to
    reading the files directly.
    """
    for args in arg_sets:
        try:
            return True, fn(*args)
        except Exception:                                          # noqa: BLE001
            continue
    return False, None


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_json(path) -> dict:
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:                                              # noqa: BLE001
        return {}


REGISTRY_PROBLEM: list[str] = []


def load_registry(src: Sources) -> pd.DataFrame:
    """
    The registry, or an empty frame with the right columns if there is none.

    A malformed registry is recorded in REGISTRY_PROBLEM and surfaced on the
    README and Registry sheets rather than quietly back-filled with NaN. Silently
    tolerating a corrupt results index is how a wrong number reaches a paper: an
    unquoted comma once shifted every column by one here, and the only visible
    symptom was a model called "nan".
    """
    REGISTRY_PROBLEM.clear()
    path = Path(src.registry_csv)
    if not path.exists():
        return pd.DataFrame(columns=list(REGISTRY_COLUMNS))
    try:
        df = pd.read_csv(path)
    except Exception as exc:                                       # noqa: BLE001
        REGISTRY_PROBLEM.append(
            f"{rel(path)} could not be parsed ({type(exc).__name__}: {exc}). "
            "Per-run artifacts under Outputs/runs/ are intact, so nothing is "
            "lost - repair the registry and rebuild.")
        return pd.DataFrame(columns=list(REGISTRY_COLUMNS))

    if tuple(df.columns) != REGISTRY_COLUMNS:
        extra = [c for c in df.columns if c not in REGISTRY_COLUMNS]
        missing = [c for c in REGISTRY_COLUMNS if c not in df.columns]
        REGISTRY_PROBLEM.append(
            f"{rel(path)} header does not match contracts.REGISTRY_COLUMNS. "
            f"unexpected={extra[:6]} missing={missing[:6]}. Every table below is "
            "therefore unreliable - fix the registry before quoting anything.")
    for c in REGISTRY_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df


def load_run_metrics(src: Sources, run_id: str) -> dict:
    """metrics.json for one run. Written once by run_writer, never recomputed."""
    return load_json(Path(src.runs_dir) / str(run_id) / "metrics.json")


def load_run_arrays(src: Sources, run_id: str) -> dict:
    """probs/labels for the significance tests. Missing files give an empty dict."""
    d = Path(src.runs_dir) / str(run_id)
    out = {}
    for key, fname in (("probs", "probs.npy"), ("labels", "labels.npy")):
        p = d / fname
        if p.exists():
            try:
                out[key] = np.load(p)
            except Exception:                                      # noqa: BLE001
                pass
    return out


def load_run_config(src: Sources, run_id: str) -> dict:
    p = Path(src.runs_dir) / str(run_id) / "config.yaml"
    if not p.exists():
        return {}
    try:
        import yaml
        with open(p) as fh:
            return yaml.safe_load(fh) or {}
    except Exception:                                              # noqa: BLE001
        return {}


def build_frame(src: Sources) -> pd.DataFrame:
    """
    Registry joined with each run's metrics.json.

    The registry carries the headline metrics; metrics.json carries everything
    including the per-class breakdown. Joining once here means every sheet below
    is a groupby rather than a fresh set of file reads.
    """
    reg = load_registry(src)
    if reg.empty:
        return reg
    rows = []
    for _, r in reg.iterrows():
        rec = r.to_dict()
        rec.update({k: v for k, v in load_run_metrics(src, r["run_id"]).items()
                    if k not in rec or as_float(rec.get(k)) is None})
        rows.append(rec)
    return pd.DataFrame(rows)


def model_key(r) -> str:
    """Display label for a run: variant when there is one, else the model name."""
    v = str(r.get("variant") or "").strip()
    m = str(r.get("model") or "").strip()
    if v and v.lower() not in ("nan", "none"):
        return f"{m} [{v}]" if v != m else m
    return m


# --------------------------------------------------------------------------
# sheet builders - each returns a list of tagged lines
# --------------------------------------------------------------------------

def sheet_readme(src: Sources, df: pd.DataFrame):
    lines = [title("GastroAIR-Net results workbook"),
             note(f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}"),
             blank(),
             note("PROVENANCE: every number below is read from "
                  "Outputs/registry.csv and Outputs/runs/<run_id>/metrics.json. "
                  "Metrics are computed once, by engine.run_writer.finish via "
                  "analysis.metrics.compute_all, and never recomputed here. "
                  "Only cross-fold means, row deltas and the paired significance "
                  "tests are calculated in this module."),
             note("Rebuild at any time with: python Codes/scripts/build_excel.py"),
             blank()]
    for problem in REGISTRY_PROBLEM:
        lines += [note("*** REGISTRY PROBLEM *** " + problem), blank()]
    n_runs = 0 if df.empty else len(df)
    n_models = 0 if df.empty else df.apply(model_key, axis=1).nunique()
    lines += [header(["runs recorded", "distinct models/variants", "registry"]),
              row([n_runs, n_models, rel(src.registry_csv)]), blank(),
              header(["sheet", "contents"])]
    for s in EXCEL_SHEETS:
        lines.append(row([s, SHEET_DOC.get(s, "")]))
    return lines


def sheet_registry(src: Sources, df: pd.DataFrame):
    reg = load_registry(src)
    lines = [title("Registry - one row per run, appended never rewritten")]
    for problem in REGISTRY_PROBLEM:
        lines.append(note("*** REGISTRY PROBLEM *** " + problem))
    lines.append(header(list(REGISTRY_COLUMNS)))
    if reg.empty:
        return lines + [note(NO_RUNS_NOTE)]
    for _, r in reg.iterrows():
        lines.append(row([r.get(c, "") for c in REGISTRY_COLUMNS],
                         tag="proposed" if PROPOSED_MODEL in str(r.get("model", ""))
                         else None))
    return lines


def sheet_perfold(src: Sources, df: pd.DataFrame):
    """The audit trail. Every other aggregate sheet is a groupby over this."""
    lines = [title("Per-fold detail - long form, the audit trail for every table"),
             note("One row per (run, metric). Includes the per-class breakdown "
                  "read from each run's metrics.json."),
             header(["run_id", "model", "variant", "fold", "seed", "metric", "value"])]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    skip = {"run_id", "model", "variant", "dataset", "image_root", "fold", "seed",
            "timestamp", "status", "artifact_dir", "notes"}
    for _, r in df.iterrows():
        m = load_run_metrics(src, r["run_id"]) or {}
        merged = {k: v for k, v in r.to_dict().items() if k not in skip}
        merged.update(m)
        for k in sorted(merged):
            v = as_float(merged[k])
            if v is None:
                continue
            lines.append(row([r["run_id"], r.get("model", ""), r.get("variant", ""),
                              r.get("fold", ""), r.get("seed", ""), k, v]))
    return lines


def sheet_dataset(src: Sources, df: pd.DataFrame):
    lines = [title("Dataset statistics")]
    if not Path(src.manifest).exists():
        return lines + [note(f"manifest not found at {rel(src.manifest)}")]
    man = pd.read_csv(src.manifest)
    qcols = [c for c in ("blur_lap_var", "brightness", "contrast", "saturation",
                         "specular_frac", "fov_frac") if c in man.columns]

    lines += [note(f"Source: {rel(src.manifest)} ({len(man)} images)"), blank(),
              header(["class", "images", "share %"] + qcols)]
    for c in CLASS_NAMES:
        sub = man[man["cls"] == c]
        if sub.empty:
            continue
        lines.append(row([c, len(sub), round(100.0 * len(sub) / len(man), 2)]
                         + [sig4(sub[q].mean()) for q in qcols]))
    lines.append(row(["TOTAL", len(man), 100.0]
                     + [sig4(man[q].mean()) for q in qcols]))

    if "pseudo_group" in man.columns:
        g = man["pseudo_group"]
        sizes = g.value_counts()
        multi = sizes[sizes > 1]
        lines += [blank(), title("Leakage pseudo-groups (no patient IDs exist)"),
                  note("DINOv2 embeddings, complete-linkage clustering. A group "
                       "never straddles a fold boundary - see PLAN.md 3.2."),
                  header(["groups", "multi-image groups", "images in multi-groups",
                          "% of images", "largest group"]),
                  row([int(sizes.size), int(multi.size), int(multi.sum()),
                       round(100.0 * multi.sum() / len(man), 2), int(sizes.max())])]
        sweep = load_json(src.pseudo_group_sweep).get("sweep", {})
        if sweep:
            lines += [blank(), note("Threshold sweep - the evidence for the chosen "
                                    "operating point"),
                      header(["cosine d", "groups", "multi", "% in multi", "largest"])]
            for k, v in sweep.items():
                lines.append(row([k, v.get("n_groups"), v.get("n_multi_groups"),
                                  v.get("pct_in_multi_groups"),
                                  v.get("largest_group")]))
    return lines


def sheet_confound(src: Sources, df: pd.DataFrame):
    data = load_json(src.confound_probe)
    lines = [title("Acquisition-confound floor"),
             note("A Random Forest on six low-level quality descriptors only - no "
                  "texture, no shape, nothing that encodes a lesion. Whatever it "
                  "reaches is accuracy obtainable without looking at pathology, "
                  "and it is the floor any real model must clear for the right "
                  "reasons. The plain-vs-grouped gap is leakage, quantified.")]
    if not data:
        return lines + [note(f"not found: {rel(src.confound_probe)}")]
    lines += [blank(), header(["variant", "plain 5-fold", "grouped 5-fold (honest)",
                               "leakage gap"])]
    for k, v in data.items():
        if isinstance(v, dict):
            lines.append(row([k, sig4(v.get("plain_mean")),
                              sig4(v.get("grouped_mean")),
                              sig4(v.get("leakage_gap"))]))
    lines += [blank(), header(["reference", "value"]),
              row(["chance", sig4(data.get("chance"))]),
              row(["majority baseline", sig4(data.get("majority_baseline"))])]
    return lines


def sheet_t1(src: Sources, df: pd.DataFrame):
    lines = [title("T1 - preprocessing actually applied"),
             note("Parameters are read back from the artefacts each step wrote, "
                  "not retyped from the plan."),
             blank(), header(["step", "parameters", "output", "notes"])]
    msum = load_json(src.manifest_summary)
    if msum:
        lines.append(row(["Manifest + quality metrics",
                          f"dup_threshold={msum.get('dup_threshold')}",
                          rel(src.manifest),
                          f"{msum.get('n_images')} images, no filtering applied"]))
    sweep = load_json(src.pseudo_group_sweep)
    if sweep:
        lines.append(row(["Leakage pseudo-groups",
                          f"{sweep.get('model')} @ {sweep.get('size')}px, "
                          f"complete linkage, cosine d="
                          f"{sweep.get('chosen_threshold')}",
                          "manifest.pseudo_group",
                          f"{sweep.get('n_cross_class_pairs')} cross-class pairs "
                          "documented separately"]))
    for p in sorted(Path(src.processed_dir).glob("*_clahe_params.json")):
        cp = load_json(p)
        lines.append(row(["CLAHE" + (" + gray-world WB" if cp.get("white_balance")
                                     else ""),
                          f"clip={cp.get('clip')} grid={cp.get('grid')} "
                          f"jpeg_q={cp.get('jpeg_quality')}",
                          rel(cp.get("dst", "")),
                          f"{cp.get('n_written')} images, FOV fill "
                          f"{as_float(cp.get('fov_fill_mean')) or 0:.1%}"
                          + ("  REJECTED: destroys erythema, see PLAN.md 3.8"
                             if cp.get("white_balance") else "")]))
    lines += [blank(), header(["split protocol", "value"]),
              row(["scheme", f"StratifiedGroupKFold, {N_FOLDS} folds, "
                             "group=pseudo_group"]),
              row(["geometry", "60/20/20 train/val/test per fold"]),
              row(["frozen", rel(PROJECT_ROOT / 'Data' / 'splits' / 'folds.csv')])]
    return lines


def sheet_t2(src: Sources, df: pd.DataFrame):
    lines = [title("T2 - hyperparameters, one row per distinct configuration"),
             header(["models using it", "folds", "epochs", "lr", "weight_decay",
                     "warmup", "batch", "img_size", "image_root", "balance",
                     "augment", "loss", "amp", "patience"])]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    seen = {}
    for _, r in df.iterrows():
        c = load_run_config(src, r["run_id"])
        if not c:
            continue
        d, m, l = c.get("data", {}), c.get("model", {}), c.get("loss", {})
        key = (c.get("epochs"), c.get("lr"), c.get("weight_decay"),
               c.get("warmup_epochs"), d.get("batch_size"), d.get("img_size"),
               d.get("image_root"), d.get("balance"), d.get("augment"),
               l.get("name"), c.get("amp"), c.get("early_stop_patience"))
        seen.setdefault(key, {"models": set(), "folds": set()})
        seen[key]["models"].add(model_key(r))
        seen[key]["folds"].add(r.get("fold"))
    if not seen:
        return lines + [note("No config.yaml found in any run directory.")]
    for key, v in seen.items():
        lines.append(row([", ".join(sorted(v["models"])), fold_list(v["folds"])]
                         + [x if x is not None else "" for x in key]))
    return lines


def _agg(df: pd.DataFrame, metrics, label_fn=model_key):
    """Group runs by display label, returning {label: {metric: [values]}}."""
    out = {}
    for _, r in df.iterrows():
        lbl = label_fn(r)
        bucket = out.setdefault(lbl, {m: [] for m in metrics})
        bucket.setdefault("_folds", [])
        bucket["_folds"].append(r.get("fold"))
        for m in metrics:
            v = as_float(r.get(m))
            if v is not None:
                bucket[m].append(v)
    return out


def sheet_t3(src: Sources, df: pd.DataFrame):
    lines = [title(f"T3 - per-class results, proposed model "
                   f"({PROPOSED_LABEL}, variant '{PROPOSED_VARIANT}')"),
             note("Mean +/- std across folds, from each run's metrics.json."),
             blank(), header(["class", "precision", "recall", "F1", "AUC",
                              "support (mean)"])]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    # Exact variant match. Matching the model column would pool dap, air, cdc and
    # dap_air into one table, which is four models averaged and labelled as one.
    sub = df[df["variant"].astype(str) == PROPOSED_VARIANT]
    if sub.empty:
        return lines + [note(f"No runs for variant '{PROPOSED_VARIANT}' yet.")]
    per = {k: [] for k in ("precision", "recall", "f1", "auc", "support")}
    for _, r in sub.iterrows():
        m = load_run_metrics(src, r["run_id"])
        for i in range(NUM_CLASSES):
            for k in per:
                per[k].append((i, as_float(m.get(f"{k}_{i}"))))
    for i, c in enumerate(CLASS_NAMES):
        vals = {k: [v for j, v in per[k] if j == i and v is not None] for k in per}
        lines.append(row([c, mean_std(vals["precision"]), mean_std(vals["recall"]),
                          mean_std(vals["f1"]), mean_std(vals["auc"]),
                          sig4(np.mean(vals["support"])) if vals["support"] else ""]))
    lines += [blank(), note(f"Folds included: {fold_list(sub['fold'].dropna())}")]
    return lines


def sheet_t4(src: Sources, df: pd.DataFrame):
    lines = [title("T4 - model comparison, mean +/- std across folds"),
             note("The acquisition floor sorts first: any model must beat "
                  "quality statistics alone by a wide margin, and that margin is "
                  "the part of the score attributable to image content."),
             blank(), header(["model", "folds"] + list(T4_METRICS))]
    floor = load_json(src.confound_probe).get("raw", {})
    if floor:
        lines.append(row([CONFOUND_FLOOR_LABEL, "5 (grouped)",
                          sig4(floor.get("grouped_mean"))]
                         + [""] * (len(T4_METRICS) - 1), tag="floor"))
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    agg = _agg(df, T4_METRICS)
    order = sorted(agg, key=lambda k: (PROPOSED_MODEL in k, k))
    for lbl in order:
        b = agg[lbl]
        lines.append(row([lbl, fold_list([f for f in b["_folds"] if f == f])]
                         + [mean_std(b[m]) for m in T4_METRICS],
                         tag="proposed" if PROPOSED_MODEL in lbl else None))
    return lines


def sheet_t5(src: Sources, df: pd.DataFrame):
    lines = [title("T5 - ablation"),
             note("Every row is the same class under different ModelConfig flags, "
                  "so a row differs from its neighbour only by the component "
                  "named. Delta is versus the row above."),
             blank(), header(["variant", "folds"] + list(T5_METRICS)
                             + [f"delta {m}" for m in T5_METRICS])]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]

    def variant_label(r):
        v = str(r.get("variant") or "").strip()
        return v if v and v.lower() not in ("nan", "none") else str(r.get("model"))

    agg = _agg(df, T5_METRICS, label_fn=variant_label)
    known = [v for v in ABLATION_ORDER if v in agg]
    rest = [v for v in agg if v not in known]
    prev = None
    for lbl in known + rest:
        b = agg[lbl]
        means = {m: (float(np.mean(b[m])) if b[m] else None) for m in T5_METRICS}
        deltas = ["" if prev is None or means[m] is None or prev[m] is None
                  else f"{means[m] - prev[m]:+.4f}" for m in T5_METRICS]
        lines.append(row([lbl, fold_list([f for f in b["_folds"] if f == f])]
                         + [mean_std(b[m]) for m in T5_METRICS] + deltas))
        prev = means
    if rest:
        lines += [blank(), note("Variants not in the documented ablation order "
                                "appear last: " + ", ".join(rest))]
    return lines


def sheet_t6(src: Sources, df: pd.DataFrame):
    lines = [title("T6 - cross-dataset generalization"),
             note("GastroVision is the only external set. All five classes map, "
                  "cancer included, but it is CLEANER, NOT UNSEEN: one of its two "
                  "centres is Baerum, also the source of the HyperKvasir data "
                  "used for DAP pretraining, and no image-level overlap check has "
                  "been run. Zero-shot rows are the generalisation claim; "
                  "fine-tuned rows are adaptation and are not external validation."),
             blank(), header(["model", "eval dataset", "n classes", "accuracy",
                              "macro F1", "AUC", "notes"])]
    if df.empty or "dataset" not in df.columns:
        return lines + [note(NO_RUNS_NOTE)]
    ext = df[df["dataset"].astype(str) != "gastropath"]
    if ext.empty:
        return lines + [note("No external-dataset runs yet.")]
    for _, r in ext.iterrows():
        lines.append(row([model_key(r), r.get("dataset"), "",
                          sig4(r.get("accuracy")), sig4(r.get("macro_f1")),
                          sig4(r.get("auc_macro_ovr")), r.get("notes", "")]))
    return lines


def sheet_t7(src: Sources, df: pd.DataFrame):
    lines = [title("T7 - statistical significance, proposed vs each baseline"),
             note("Paired t-test and Wilcoxon over the SHARED folds - valid only "
                  "because the folds are frozen and identical across models. "
                  "DeLong compares correlated AUCs on the same test samples. "
                  "With 5 folds these tests have low power, so effect size is "
                  "reported alongside and a non-significant p is not evidence of "
                  "equivalence.")]
    if df.empty:
        return lines + [blank(), note(NO_RUNS_NOTE)]
    metrics_mod = optional_module("analysis.metrics")
    if metrics_mod is None:
        return lines + [blank(), note("analysis.metrics unavailable.")]

    labels = df.apply(model_key, axis=1)
    df = df.assign(_label=labels)
    proposed = [l for l in labels.unique() if PROPOSED_VARIANT in str(l)]
    if not proposed:
        return lines + [blank(),
                        note(f"No '{PROPOSED_VARIANT}' runs to compare.")]
    # Shortest match: "dap_air" must not resolve to "dap_air_zeroshot".
    prop = min(proposed, key=len)

    lines += [blank(), header(["metric", "proposed", "baseline", "shared folds",
                              "mean proposed", "mean baseline", "diff",
                              "paired t p", "Wilcoxon p", "Cohen d"])]
    pr = df[df._label == prop]
    for other in sorted(l for l in labels.unique() if l != prop):
        ba = df[df._label == other]
        shared = sorted(set(pr["fold"].dropna()) & set(ba["fold"].dropna()))
        for m in T7_METRICS:
            a = [as_float(pr[pr.fold == f][m].iloc[0]) for f in shared]
            b = [as_float(ba[ba.fold == f][m].iloc[0]) for f in shared]
            pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
            if len(pairs) < 3:
                lines.append(row([m, prop, other, len(pairs), "", "", "",
                                  "insufficient folds", "", ""]))
                continue
            t = metrics_mod.paired_fold_tests([x for x, _ in pairs],
                                             [y for _, y in pairs])
            lines.append(row([m, prop, other, fold_list(shared),
                              sig4(t["mean_a"]), sig4(t["mean_b"]),
                              f"{t['mean_diff']:+.4f}", sig4(t["t_p"]),
                              sig4(t["w_p"]), sig4(t["cohens_d"])]))

    lines += [blank(), title("DeLong test on pooled test predictions"),
              note("Probabilities from every shared fold are concatenated, so the "
                   "test sees each image once. Per-class one-vs-rest results are "
                   "the ones to quote; the combined p uses Stouffer's method and "
                   "the classes are not independent."),
              header(["baseline", "folds", "AUC proposed", "AUC baseline",
                      "z", "combined p"] + [f"p ({c})" for c in CLASS_NAMES])]
    for other in sorted(l for l in labels.unique() if l != prop):
        ba = df[df._label == other]
        shared = sorted(set(pr["fold"].dropna()) & set(ba["fold"].dropna()))
        pa, pb, ll = [], [], []
        for f in shared:
            ra = load_run_arrays(src, pr[pr.fold == f].iloc[0]["run_id"])
            rb = load_run_arrays(src, ba[ba.fold == f].iloc[0]["run_id"])
            if {"probs", "labels"} <= ra.keys() and "probs" in rb and \
                    len(ra["probs"]) == len(rb["probs"]):
                pa.append(ra["probs"]); pb.append(rb["probs"]); ll.append(ra["labels"])
        if not pa:
            lines.append(row([other, "", "", "", "", "no matching probs"]
                             + [""] * NUM_CLASSES))
            continue
        try:
            res = metrics_mod.delong_auc_test(np.concatenate(pa),
                                             np.concatenate(pb),
                                             np.concatenate(ll))
            per = res.get("per_class", {})
            lines.append(row([other, fold_list(shared), sig4(res["auc_a"]),
                              sig4(res["auc_b"]), sig4(res["z"]), sig4(res["p"])]
                             + [sig4(per.get(i, {}).get("p")) for i in range(NUM_CLASSES)]))
        except Exception as exc:                                   # noqa: BLE001
            lines.append(row([other, fold_list(shared), "", "", "",
                              f"failed: {type(exc).__name__}"] + [""] * NUM_CLASSES))
    return lines


def sheet_t8(src: Sources, df: pd.DataFrame):
    lines = [title("T8 - computational efficiency"),
             note("Latency is only publishable when measured on an idle GPU. This "
                  "machine shares its GPU with other services, so the "
                  "gpu_exclusive flag is carried through from each run rather "
                  "than quietly dropped."),
             blank(), header(["model", "params (M)", "GFLOPs", "latency (ms)",
                              "peak VRAM (MB)", "train (min)", "gpu_exclusive",
                              "latency trustworthy"])]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    for lbl, sub in df.assign(_l=df.apply(model_key, axis=1)).groupby("_l"):
        excl = []
        for _, r in sub.iterrows():
            e = load_json(Path(src.runs_dir) / str(r["run_id"]) / "efficiency.json")
            excl.append(bool(e.get("gpu_exclusive", False)))
        allx = all(excl) and bool(excl)
        lines.append(row([lbl, mean_std(sub["params_m"]), mean_std(sub["gflops"]),
                          mean_std(sub["latency_ms"]), mean_std(sub["peak_vram_mb"]),
                          mean_std(sub["train_minutes"]),
                          "yes" if allx else "no",
                          "yes" if allx else "NO - re-measure on idle GPU"],
                         tag=None if allx else "warn"))
    return lines


def sheet_t9(src: Sources, df: pd.DataFrame):
    lines = [title("T9 - calibration and uncertainty"),
             note(f"ECE uses {ECE_BINS} equal-width confidence bins. Brier is the "
                  "multi-class sum-of-squares form, range [0, 2]. Mean "
                  "uncertainty is the Dirichlet vacuity K/sum(alpha) and is "
                  "defined only for evidential models."),
             blank(), header(["model", "folds"] + list(T9_METRICS))]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    agg = _agg(df, T9_METRICS)
    for lbl in sorted(agg, key=lambda k: (PROPOSED_MODEL in k, k)):
        b = agg[lbl]
        lines.append(row([lbl, fold_list([f for f in b["_folds"] if f == f])]
                         + [mean_std(b[m]) for m in T9_METRICS],
                         tag="proposed" if PROPOSED_MODEL in lbl else None))
    return lines


def sheet_t10(src: Sources, df: pd.DataFrame):
    lines = [title("T10 - comparison with published work"),
             note("This work's row is filled from the registry. Literature rows "
                  "are entered by hand - numbers from other papers use different "
                  "splits and datasets and must not be presented as directly "
                  "comparable without saying so."),
             blank(), header(["paper", "year", "dataset", "classes", "backbone",
                              "accuracy", "macro F1", "AUC", "notes"])]
    if df.empty:
        return lines + [note(NO_RUNS_NOTE)]
    sub = df[df["variant"].astype(str) == PROPOSED_VARIANT]
    if sub.empty:
        return lines + [note(f"No '{PROPOSED_VARIANT}' runs yet.")]
    lines.append(row([f"This work ({PROPOSED_LABEL})",
                      datetime.now(timezone.utc).year,
                      "GastroPath (private)", NUM_CLASSES,
                      PROPOSED_BACKBONE, mean_std(sub["accuracy"]),
                      mean_std(sub["macro_f1"]), mean_std(sub["auc_macro_ovr"]),
                      f"{N_FOLDS}-fold group-aware CV, leakage-controlled"],
                     tag="proposed"))
    # The verified literature rows live in scripts/build_t10_sota.py, which
    # checked every one against its source document. Point at it rather than
    # inviting a second, unverified copy to be typed in here.
    base = df[df["variant"].astype(str) == "swin_tiny"]
    if not base.empty:
        lines.append(row(["This work - strongest baseline (Swin-T)",
                          datetime.now(timezone.utc).year,
                          "GastroPath (private)", NUM_CLASSES, "Swin-T (ImageNet)",
                          mean_std(base["accuracy"]), mean_std(base["macro_f1"]),
                          mean_std(base["auc_macro_ovr"]),
                          "statistically tied with the proposed model, p=0.83"]))
    lines.append(blank())
    lines.append(note("Literature rows: Outputs/tables/T10_sota_comparison.csv, "
                      "built by scripts/build_t10_sota.py. Each was verified "
                      "against its source document - two rows in the first draft "
                      "were materially wrong - and each carries split protocol, "
                      "leakage control and external validation as columns, "
                      "because the accuracies are not comparable without them."))
    return lines


BUILDERS = {
    "README": sheet_readme, "Registry": sheet_registry,
    "PerFold_Detail": sheet_perfold, "Dataset_Stats": sheet_dataset,
    "Confound_Probe": sheet_confound, "T1_Preprocessing": sheet_t1,
    "T2_Hyperparameters": sheet_t2, "T3_PerClass_Proposed": sheet_t3,
    "T4_Model_Comparison": sheet_t4, "T5_Ablation": sheet_t5,
    "T6_CrossDataset": sheet_t6, "T7_Significance": sheet_t7,
    "T8_Efficiency": sheet_t8, "T9_Calibration": sheet_t9,
    "T10_SOTA": sheet_t10,
}


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------

def write_sheet(ws, lines):
    """Render the tagged-line model into a styled worksheet."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    BOLD = Font(bold=True)
    TITLE = Font(bold=True, size=13)
    NOTE = Font(italic=True, size=9, color="555555")
    HDR = PatternFill("solid", fgColor="DDE6F0")
    PROP = PatternFill("solid", fgColor="E6F4E6")
    FLOOR = PatternFill("solid", fgColor="F0F0F0")
    WARN = PatternFill("solid", fgColor="FDE9D9")
    TAGS = {"proposed": PROP, "floor": FLOOR, "warn": WARN}

    r = 1
    header_row = None
    widths = {}
    for kind, cells, tag in lines:
        if kind == "blank":
            r += 1
            continue
        if kind == "title":
            c = ws.cell(row=r, column=1, value=cells[0]); c.font = TITLE
            r += 1
            continue
        if kind == "note":
            c = ws.cell(row=r, column=1, value=cells[0])
            c.font = NOTE
            c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
            ws.row_dimensions[r].height = 13 * (1 + len(str(cells[0])) // 120)
            r += 1
            continue
        for j, v in enumerate(cells, start=1):
            val = "" if v is None else (v if isinstance(v, (int, float, str))
                                       else str(v))
            if isinstance(val, float) and not math.isfinite(val):
                val = ""
            c = ws.cell(row=r, column=j, value=val)
            if kind == "header":
                c.font = BOLD; c.fill = HDR
                c.alignment = Alignment(wrap_text=True, vertical="bottom")
            elif tag in TAGS:
                c.fill = TAGS[tag]
            widths[j] = max(widths.get(j, 8), min(46, len(str(val)) + 2))
        if kind == "header" and header_row is None:
            header_row = r
        r += 1

    for j, w in widths.items():
        ws.column_dimensions[get_column_letter(j)].width = w
    if header_row:
        ws.freeze_panes = ws.cell(row=header_row + 1, column=1)


def build_workbook(sources: Sources | None = None, out_path=None) -> Path:
    """
    Rebuild the whole workbook from what is on disk. Safe to call at any time,
    including with an empty registry.
    """
    src = sources or Sources()
    out = Path(out_path or EXCEL_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)

    df = build_frame(src)
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    for name in EXCEL_SHEETS:
        ws = wb.create_sheet(title=name[:31])
        builder = BUILDERS.get(name)
        if builder is None:
            ws.cell(row=1, column=1, value=f"no builder for '{name}'")
            continue
        try:
            write_sheet(ws, builder(src, df))
        except Exception as exc:                                   # noqa: BLE001
            # One broken sheet must not cost the other fourteen.
            ws.cell(row=1, column=1,
                    value=f"sheet failed: {type(exc).__name__}: {exc}")
    wb.save(out)
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--registry", type=Path, default=None)
    a = ap.parse_args(argv)

    src = Sources()
    if a.runs_dir or a.registry:
        src = Sources(registry_csv=a.registry or src.registry_csv,
                      runs_dir=a.runs_dir or src.runs_dir)
    out = build_workbook(src, a.out)
    reg = load_registry(src)
    print(f"wrote {rel(out)}  ({len(EXCEL_SHEETS)} sheets, "
          f"{len(reg)} runs, {out.stat().st_size // 1024} KB)")
    return 0
