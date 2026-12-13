"""
T3 / T4 / T6 - the class-wise and overall results tables, for any dataset.

    python Codes/scripts/build_tables.py
    python Codes/scripts/build_tables.py --variant swin_tiny --sort macro_f1

PROVENANCE. Nothing here computes a metric. Every number is read from
Outputs/registry.csv and Outputs/runs/<run_id>/metrics.json, which were written
once by engine.run_writer.finish() via analysis.metrics.compute_all. The only
arithmetic in this module is the mean and the sample std across folds. Where a
number does not exist it is printed as "not available" with the reason, never
back-filled.

metrics.json wins over the registry when the two carry the same key: the
registry rounds every cell to 6 dp on write, metrics.json does not. A
disagreement beyond 5e-6 is not silently resolved - it is reported as a
provenance problem, because the two files disagreeing means one of them is stale.

THREE FAMILIES, NOT THIRTEEN ROWS. The variant list is imported from
analysis.significance.FAMILIES so family membership has exactly one definition in
the project: 5 baselines and 4 proposed ablation rows. A flat
9-row table hides the structure the ablation was designed to show, and it also
invites the reader to compare a baseline against an ablation rung as if the two
were the same kind of claim. Variants present in the registry but absent from
FAMILIES are shown last under "unassigned" rather than being dropped or quietly
counted as proposed rows.

THE FLOOR ROW SORTS FIRST IN T4. PLAN.md 3.7 measured a Random Forest on six
low-level acquisition-quality features only - no texture, no shape, nothing that
encodes a lesion - at 0.5137 grouped accuracy. A model must beat acquisition
statistics before any comparison between models means anything, so the floor is
row one and the margin above it is the part of a score attributable to image
content. The floor is read from Outputs/tables/confound_probe.json and its probe
variant is matched to the image_root the runs actually used, because the CLAHE
probe (0.5448) is a different floor from the raw one.

EVERY CONTESTABLE CHOICE IS WRITTEN OUT. Family assignment, the T3 variant
selection rule, which probe variant became the floor, how a zero-shot row is
told apart from a fine-tuned one, which runs were excluded, and the full text of
every external-dataset caveat all land in Outputs/tables/table_decisions.json.
A reviewer should never have to read this file to audit a table built by it.

Formatting: 4 significant figures throughout, sample std (ddof=1), and no std is
ever printed for n=1 - such a cell reads "0.8431 (n=1)" so a single-fold row
cannot be mistaken for a 5-fold one.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# sig4/as_float are imported rather than rewritten so a number formats
# identically in the workbook and in the manuscript table.
from analysis.excel_report import as_float, sig4  # noqa: E402
from analysis.significance import FAMILIES  # noqa: E402
from contracts import (CLASS_NAMES, NUM_CLASSES, N_FOLDS,  # noqa: E402
                       PROJECT_ROOT, REGISTRY_CSV, RUNS_DIR, RunConfig)

TABLES_DIR = PROJECT_ROOT / "Outputs" / "tables"
CONFOUND_PROBE = TABLES_DIR / "confound_probe.json"

# Taken from the contract's own default rather than retyped, so renaming the
# dataset in contracts.py renames it here too.
MAIN_DATASET = RunConfig.__dataclass_fields__["dataset"].default

NA = "not available"

# Must stay a subset of analysis.significance.FAMILIES: build_t4 looks each name
# up there to know how many folds a complete family should have. An entry here
# with no counterpart there is a KeyError, not a silently empty section.
FAMILY_ORDER = ("baseline", "proposed_ablation")
FAMILY_LABEL = {
    "baseline": "Baseline",
    "proposed_ablation": "Proposed ablation",
    "unassigned": "Unassigned",
    "floor": "Acquisition floor",
}
FLOOR_VARIANT = "quality_rf_floor"

# Registry cells that identify a run. They come from the registry and are never
# overwritten by metrics.json, so the registry stays the index of record.
IDENTITY_COLUMNS = ("run_id", "model", "variant", "dataset", "image_root",
                    "fold", "seed", "timestamp", "status", "artifact_dir",
                    "notes")

T4_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
              "auc_macro_ovr", "ece", "brier", "expected_cost")
T6_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "auc_macro_ovr",
              "ece", "expected_cost")
T3_FIELDS = ("precision", "recall", "f1", "auc")

# Short headers for the manuscript. The CSV keeps the machine-readable names.
LATEX_HEADER = {
    "family": "Family", "variant": "Model", "folds": "Folds",
    "accuracy": "Acc.", "balanced_accuracy": "Bal.\\ acc.",
    "macro_f1": "Macro F1", "weighted_f1": "Wtd.\\ F1",
    "auc_macro_ovr": "AUC", "ece": "ECE", "brier": "Brier",
    "expected_cost": "Cost", "note": "Note", "class": "Class",
    "precision": "Precision", "recall": "Recall", "f1": "F1", "auc": "AUC",
    "support_per_fold": "Support/fold", "support_total": "Support (total)",
    "dataset": "Dataset", "protocol": "Protocol", "caveats": "Caveats",
}

# --------------------------------------------------------------------------
# protocol detection
# --------------------------------------------------------------------------
# The registry has no protocol column (contracts.REGISTRY_COLUMNS is fixed), so
# an external row's protocol is recovered from tokens in its run_id, variant and
# notes. A row that matches nothing is labelled "protocol not recorded" and kept
# visibly separate: silently folding an unlabelled external run in with the
# zero-shot rows would let a fine-tuned number be read as a generalisation
# result, which is the single most misleading thing this table could do.

PROTOCOL_TOKENS = (
    ("zero-shot", ("zero-shot", "zero_shot", "zeroshot")),
    ("fine-tune", ("fine-tune", "fine_tune", "finetune")),
    ("linear-probe", ("linear-probe", "linear_probe", "linprobe")),
)
PROTOCOL_IN_DOMAIN = f"in-domain {N_FOLDS}-fold CV"
PROTOCOL_UNKNOWN = "protocol not recorded"
PROTOCOL_ORDER = (PROTOCOL_IN_DOMAIN, "zero-shot", "fine-tune",
                  "linear-probe", PROTOCOL_UNKNOWN, NA)

# --------------------------------------------------------------------------
# dataset provenance and the caveats that must travel with the numbers
# --------------------------------------------------------------------------
# Caveat text lives here, is printed under every table it applies to, is written
# into the LaTeX as a footnote, and is keyed by id in the caveats column of the
# CSV so the full wording is recoverable from table_decisions.json. It is
# deliberately not a code comment: a reader of the CSV must not be able to
# mistake a shared-centre external set for an unseen one, nor a fine-tuned row
# for a zero-shot one.

CAVEATS = {
    "gastropath_floor": (
        "In-domain 5-fold group-aware CV on the frozen folds in "
        "Data/splits/folds.csv. Compare against the 0.5137 acquisition floor, "
        "not against 0.2 chance: six low-level quality features alone reach "
        "0.5137 on these classes (PLAN.md 3.7)."),
    "gastrovision_clean": (
        "GastroVision: 27 source classes, two centres (Baerum, Norway and "
        "Karolinska, Sweden). All five GastroPath classes are mappable here, "
        "Cancer included. CLEANER, NOT UNSEEN: the Baerum centre is also the "
        "source of HyperKvasir, which supplied the DAP pretraining checkpoint, "
        "and no image-level overlap check has been run."),
    "gastrovision_mapping": (
        "The 27 GastroVision classes are collapsed to the 5 GastroPath "
        "classes. That mapping is the most contestable decision in this table "
        "and is not made here - it belongs to the external-evaluation script "
        "and must be read alongside these numbers."),
    "gastrovision_cancer_site": (
        "The Cancer row is mapped from colorectal cancer only, whereas "
        "GastroPath's Cancer class is not restricted to the colon. It therefore "
        "tests a site-shifted subset of that class, not the class."),
}

DATASETS = {
    MAIN_DATASET: {
        "label": "GastroPath (in-domain)",
        "root": "GastroPath Dataset",
        "n_classes": NUM_CLASSES,
        "caveats": ("gastropath_floor",),
    },
    "gastrovision": {
        "label": "GastroVision (external)",
        "root": "Data/external/gastrovision",
        "n_classes": 27,
        "caveats": ("gastrovision_clean", "gastrovision_mapping",
                    "gastrovision_cancer_site"),
    },
}
EXTERNAL_DATASETS = tuple(k for k in DATASETS if k != MAIN_DATASET)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

UNKNOWN_DATASET_NOTE = ("dataset not declared in result_tables.DATASETS, so no "
                        "caveat could be attached - add it there before quoting "
                        "this row")


def dataset_meta(ds) -> tuple:
    """
    (metadata, resolved_key) for a dataset string, matching by longest prefix.

    run_external_pipeline.sh warns that a fine-tune arm may record its dataset as
    "gastrovision_ft" rather than "gastrovision". Exact-key lookup would drop
    such a row into the unknown bucket with an empty caveat column, which is the
    one failure this table must not have: a "gastrovision_ft" row stripped of its
    shared-centre caveat reads as clean external validation when it is not.
    Prefix matching keeps the caveats attached; a dataset matching nothing is
    labelled loudly rather than shown bare.
    """
    ds = str(ds)
    if ds in DATASETS:
        return DATASETS[ds], ds
    hits = [k for k in DATASETS if ds.startswith(k)]
    if hits:
        key = max(hits, key=len)
        return DATASETS[key], key
    return {"label": ds, "root": "", "n_classes": NA,
            "caveats": (), "unknown": True}, None


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------

def mean_std_cell(values) -> str:
    """
    'mean ± std' at 4 sig figs, or 'mean (n=1)' when there is one fold.

    The n=1 case is spelled out in the cell rather than left to the folds
    column, so a single-fold diagnostic row cannot be read as a 5-fold result
    after the table is cropped for a manuscript.
    """
    vals = [v for v in (as_float(v) for v in values) if v is not None]
    if not vals:
        return NA
    if len(vals) == 1:
        return f"{sig4(vals[0])} (n=1)"
    return f"{sig4(float(np.mean(vals)))} ± {sig4(float(np.std(vals, ddof=1)))}"


def _ddof1(values):
    """Sample std of a fold list, or None when there are fewer than two folds."""
    vals = [v for v in (as_float(v) for v in (values or [])) if v is not None]
    if len(vals) < 2:
        return None
    return float(np.std(vals, ddof=1))


def fold_cell(folds) -> str:
    """'5' for a complete sweep, '4 (0,1,3,4)' when a fold is missing."""
    fs = sorted({int(f) for f in folds if as_float(f) is not None})
    if fs == list(range(N_FOLDS)):
        return str(len(fs))
    return f"{len(fs)} ({','.join(str(f) for f in fs)})"


def rel(path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except (ValueError, OSError):
        return str(p)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def load_frame(registry_csv=REGISTRY_CSV, runs_dir=RUNS_DIR):
    """
    Registry rows enriched with each run's metrics.json.

    Returns (frame, provenance). The registry is the index of record - a run
    directory with no registry row is reported, not adopted - and metrics.json
    supplies both the full-precision metrics and the per-class breakdown, which
    the registry does not carry at all.
    """
    prov = {"registry": rel(registry_csv), "runs_dir": rel(runs_dir),
            "n_registry_rows": 0, "n_metrics_json_read": 0,
            "runs_missing_metrics_json": [], "runs_not_ok": [],
            "run_dirs_without_registry_row": [],
            "run_dirs_incomplete": [], "value_disagreements": []}

    if not Path(registry_csv).exists():
        prov["problem"] = f"{rel(registry_csv)} does not exist"
        return pd.DataFrame(), prov
    reg = pd.read_csv(registry_csv)
    prov["n_registry_rows"] = int(len(reg))

    rows = []
    for _, r in reg.iterrows():
        rec = r.to_dict()
        run_id = str(rec.get("run_id"))
        mpath = Path(runs_dir) / run_id / "metrics.json"
        if not mpath.exists():
            prov["runs_missing_metrics_json"].append(run_id)
        else:
            prov["n_metrics_json_read"] += 1
            met = json.loads(mpath.read_text())
            for key, value in met.items():
                if key in IDENTITY_COLUMNS:
                    continue
                v = as_float(value)
                if v is None:
                    continue
                old = as_float(rec.get(key))
                if old is not None and abs(old - v) > 5e-6:
                    prov["value_disagreements"].append(
                        {"run_id": run_id, "metric": key,
                         "registry": old, "metrics_json": v})
                rec[key] = v
        if str(rec.get("status")) != "ok":
            prov["runs_not_ok"].append(
                {"run_id": run_id, "status": str(rec.get("status"))})
        rows.append(rec)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[df["status"].astype(str) == "ok"].copy()
        df["family"] = df["variant"].map(variant_family)
        df["protocol"] = [detect_protocol(r) for _, r in df.iterrows()]

    known = set(reg["run_id"].astype(str))
    for d in sorted(p for p in Path(runs_dir).glob("*") if p.is_dir()):
        if d.name in known:
            continue
        if (d / "metrics.json").exists():
            prov["run_dirs_without_registry_row"].append(d.name)
        else:
            prov["run_dirs_incomplete"].append(d.name)
    return df, prov


def variant_family(variant) -> str:
    for fam in FAMILY_ORDER:
        if str(variant) in FAMILIES.get(fam, ()):
            return fam
    return "unassigned"


def detect_protocol(row) -> str:
    """Which evaluation protocol produced this row. See PROTOCOL_TOKENS."""
    if str(row.get("dataset")) == MAIN_DATASET:
        return PROTOCOL_IN_DOMAIN
    hay = " ".join(str(row.get(k, "")) for k in
                   ("run_id", "variant", "notes")).lower()
    for label, tokens in PROTOCOL_TOKENS:
        if any(t in hay for t in tokens):
            return label
    return PROTOCOL_UNKNOWN


def load_floor(image_roots, probe_path=CONFOUND_PROBE) -> dict:
    """
    The acquisition-confound floor for the image_root the runs actually used.

    CLAHE has its own floor (0.5448, higher than raw's 0.5137 - it amplifies the
    per-class sharpness differences the probe exploits), so quoting the raw floor
    against CLAHE runs would understate what the model has to beat. When runs
    disagree on image_root the raw floor is used and the mismatch is recorded.
    """
    out = {"source": rel(probe_path), "available": False}
    if not Path(probe_path).exists():
        out["reason"] = f"{rel(probe_path)} not found"
        return out
    data = json.loads(Path(probe_path).read_text())
    roots = sorted({str(r) for r in image_roots if str(r) != "nan"})
    key = roots[0] if len(roots) == 1 and roots[0] in data else "raw"
    if len(roots) > 1:
        out["image_root_mismatch"] = roots
    probe = data.get(key)
    if not isinstance(probe, dict):
        out["reason"] = f"no '{key}' entry in {rel(probe_path)}"
        return out
    out.update({
        "available": True,
        "probe_variant": key,
        "image_roots_in_table": roots,
        "protocol": "group-aware StratifiedGroupKFold, the honest protocol",
        "grouped_accuracy_mean": probe.get("grouped_mean"),
        "grouped_accuracy_std_stored": probe.get("grouped_std"),
        "grouped_accuracy_std_ddof1": _ddof1(probe.get("grouped_folds")),
        "std_divisor_note": (
            "the probe JSON stores a population std (ddof=0); the table "
            "recomputes it with ddof=1 from grouped_folds so the floor row "
            "disperses the same way as every model row, which moves it from "
            f"{sig4(probe.get('grouped_std'))} to "
            f"{sig4(_ddof1(probe.get('grouped_folds')))}"),
        "grouped_folds": probe.get("grouped_folds"),
        "plain_accuracy_mean": probe.get("plain_mean"),
        "leakage_gap": probe.get("leakage_gap"),
        "chance": data.get("chance"),
        "majority_baseline": data.get("majority_baseline"),
        "features": ("FOV-restricted Laplacian variance, brightness, contrast, "
                     "saturation, specular fraction, FOV fill"),
        "undefined_metrics": (
            "A Random Forest on six quality features stores no per-sample "
            "probability vector over the 5 classes, so every metric other than "
            "accuracy is undefined for this row rather than missing."),
    })
    return out


def count_images(root) -> object:
    """Images on disk under a dataset root, or NA when it is absent."""
    p = PROJECT_ROOT / root
    if not p.exists():
        return NA
    return sum(1 for f in p.rglob("*")
               if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)


# --------------------------------------------------------------------------
# T3 - per-class, one variant
# --------------------------------------------------------------------------

def pick_t3_variant(df, family="proposed_ablation") -> tuple:
    """
    Highest mean macro-F1 within a family, so the table is not hardcoded to
    whichever variant happened to win when the module was written.
    """
    sub = df[df["family"] == family]
    if sub.empty:
        return None, f"no runs in family '{family}'"
    means = sub.groupby("variant")["macro_f1"].mean().sort_values(
        ascending=False)
    best = str(means.index[0])
    rule = (f"highest mean macro_f1 within family '{family}' over the runs in "
            f"the registry: {best} at {sig4(means.iloc[0])}")
    return best, rule


def build_t3(df, variant, dataset=MAIN_DATASET):
    """Per-class precision/recall/F1/support/AUC, mean ± std across folds."""
    sub = df[(df["variant"].astype(str) == str(variant))
             & (df["dataset"].astype(str) == str(dataset))]
    notes = [f"T3 - per-class results for '{variant}' on {dataset}, "
             f"mean ± std across folds.",
             "Class order is contracts.CLASS_NAMES; row order is not sorted by "
             "any score."]
    if sub.empty:
        return pd.DataFrame(), notes + [
            f"{NA}: no runs for variant '{variant}' on dataset '{dataset}' in "
            f"the registry."]

    rows = []
    for i, cls in enumerate(CLASS_NAMES):
        cells = {"class": cls}
        for field in T3_FIELDS:
            col = f"{field}_{i}"
            cells[field] = (mean_std_cell(sub[col]) if col in sub else NA)
        sup = [as_float(v) for v in sub.get(f"support_{i}", [])]
        sup = [v for v in sup if v is not None]
        cells["support_per_fold"] = mean_std_cell(sup) if sup else NA
        cells["support_total"] = str(int(sum(sup))) if sup else NA
        rows.append(cells)

    # The macro row is the stored macro metric, not the mean of the five cells
    # above: metrics.json is the one place a metric is defined, and macro AUC in
    # particular excludes classes absent from a fold rather than averaging nan.
    macro = {"class": "macro (from metrics.json)"}
    for field, col in (("precision", "macro_precision"),
                       ("recall", "macro_recall"), ("f1", "macro_f1"),
                       ("auc", "auc_macro_ovr")):
        macro[field] = mean_std_cell(sub[col]) if col in sub else NA
    macro["support_per_fold"] = mean_std_cell(sub["n_test"]) \
        if "n_test" in sub else NA
    macro["support_total"] = str(int(sum(
        v for v in (as_float(x) for x in sub.get("n_test", [])) if v)))
    rows.append(macro)

    notes += [
        f"Folds: {fold_cell(sub['fold'])}. Support is per test fold; the total "
        "column sums the folds, which is the whole dataset when the folds "
        "partition it.",
        "The macro row is read from metrics.json (macro_precision, "
        "macro_recall, macro_f1, auc_macro_ovr), not averaged from the five "
        "class rows - macro AUC drops classes that are absent from a fold.",
    ]
    return pd.DataFrame(rows), notes


# --------------------------------------------------------------------------
# T4 - overall comparison, grouped into families, floor first
# --------------------------------------------------------------------------

def build_t4(df, dataset=MAIN_DATASET, sort="declared", floor=None):
    """One row per variant plus the acquisition floor first. Returns (df, notes,
    rule_rows) where rule_rows are the row indices a family block starts at."""
    notes = [f"T4 - overall comparison on {dataset}, mean ± std across folds.",
             "Row 1 is the acquisition-confound floor, not a model: a variant "
             "that does not clear it by a wide margin is reading acquisition "
             "statistics, not pathology.",
             "Rows are grouped into the three families the ablation was "
             "designed around; the family column says which."]
    rows, rule_rows = [], []
    floor = floor if floor is not None else {"available": False}

    if floor.get("available"):
        cell = mean_std_cell(floor.get("grouped_folds") or [])
        if cell == NA:
            cell = sig4(floor.get("grouped_accuracy_mean"))
        row = {"family": FAMILY_LABEL["floor"], "variant": FLOOR_VARIANT,
               "folds": fold_cell(range(len(floor.get("grouped_folds") or [])))}
        for m in T4_METRICS:
            row[m] = cell if m == "accuracy" else NA
        row["note"] = (f"quality-only Random Forest, {floor['probe_variant']} "
                       "images, 6 features, no image content")
        rows.append(row)
        notes.append(
            f"Floor: {floor['features']} -> {sig4(floor['grouped_accuracy_mean'])} "
            f"grouped accuracy on the '{floor['probe_variant']}' images "
            f"(chance {sig4(floor['chance'])}, majority "
            f"{sig4(floor['majority_baseline'])}). Source "
            f"{floor['source']}. {floor['undefined_metrics']}")
    else:
        notes.append(f"Acquisition floor row: {NA} - "
                     f"{floor.get('reason', 'no confound probe')}.")

    sub = df[df["dataset"].astype(str) == str(dataset)] if not df.empty \
        else df
    if sub.empty:
        return pd.DataFrame(rows), notes + [
            f"{NA}: no runs for dataset '{dataset}' in the registry."], rule_rows

    for fam in list(FAMILY_ORDER) + ["unassigned"]:
        fsub = sub[sub["family"] == fam]
        if fsub.empty:
            continue
        rule_rows.append(len(rows))
        for variant in order_variants(fsub, fam, sort):
            vsub = fsub[fsub["variant"].astype(str) == variant]
            row = {"family": FAMILY_LABEL[fam], "variant": variant,
                   "folds": fold_cell(vsub["fold"])}
            for m in T4_METRICS:
                row[m] = mean_std_cell(vsub[m]) if m in vsub else NA
            row["note"] = ("not in analysis.significance.FAMILIES"
                           if fam == "unassigned" else "")
            rows.append(row)

    for fam in FAMILY_ORDER:
        want = len(FAMILIES[fam])
        got = sub[sub["family"] == fam]["variant"].nunique()
        notes.append(f"family '{FAMILY_LABEL[fam]}': {got} of {want} declared "
                     f"variants present" + ("" if got == want else
                     f" - missing {sorted(set(FAMILIES[fam]) - set(sub.variant))}"))
    extra = sorted(set(sub[sub["family"] == "unassigned"]["variant"]))
    if extra:
        notes.append("Variants outside the three declared families, shown last "
                     f"and excluded from the family counts: {extra}.")
    notes.append("Significance is NOT in this table. A difference between two "
                 "rows here is not a significant difference - see T7 and quote "
                 "the correction family the p came from.")
    return pd.DataFrame(rows), notes, rule_rows


def order_variants(sub, family, sort) -> list:
    """
    Declared order by default, so the ablation ladder keeps the sequence it was
    designed to be read in; --sort macro_f1 for a ranked view.
    """
    present = [str(v) for v in sub["variant"].unique()]
    if sort == "macro_f1":
        means = sub.groupby("variant")["macro_f1"].mean()
        return [str(v) for v in means.sort_values(ascending=False).index]
    declared = [v for v in FAMILIES.get(family, ()) if v in present]
    return declared + sorted(v for v in present if v not in declared)


# --------------------------------------------------------------------------
# T6 - the same, grouped by dataset, zero-shot and fine-tune on separate rows
# --------------------------------------------------------------------------

def build_t6(df, sort="declared"):
    """
    Cross-dataset grid. Returns (long, wide, notes, rule_rows).

    Long form is the primary table: one row per dataset x protocol x variant, so
    a zero-shot number can never sit in the same row as a fine-tuned one. Wide
    form puts the datasets side by side on macro-F1 for the manuscript.
    """
    notes = ["T6 - cross-dataset results. One row per dataset x protocol x "
             "variant; zero-shot and fine-tuned evaluations are never merged.",
             "A dataset with no runs keeps its row so the gap is visible, and "
             "carries its caveats regardless.",
             "The folds column means different things by row. On a GastroPath "
             "row it is the frozen 5-fold group-aware CV, so the folds "
             "partition the test data. On an external row it is the number of "
             "GastroPath-trained checkpoints applied to that external set - "
             "the external set is NOT cross-validated, each fold's model sees "
             "all of it - so the spread there is across checkpoints, not "
             "across held-out subsets."]
    rows, rule_rows, columns = [], [], []
    seen = list(DATASETS)
    if not df.empty:
        # Sorted so that every arm of one dataset is adjacent - gastrovision
        # immediately followed by gastrovision_ft - rather than the declared
        # datasets first and the fine-tune arms in a separate alphabetical block
        # at the bottom. Unknown datasets sort last, where they are conspicuous.
        order = {k: i for i, k in enumerate(DATASETS)}
        extra = {str(d) for d in df["dataset"]} - set(DATASETS)
        seen = sorted(set(seen) | extra,
                      key=lambda d: (order.get(dataset_meta(d)[1], len(order)),
                                     d != dataset_meta(d)[1], d))

    for ds in seen:
        meta, key = dataset_meta(ds)
        cav = ";".join(meta["caveats"])
        sub = df[df["dataset"].astype(str) == ds] if not df.empty else df
        rule_rows.append(len(rows))
        if sub.empty:
            row = {"dataset": ds, "protocol": NA, "family": NA, "variant": NA,
                   "folds": NA}
            row.update({m: NA for m in T6_METRICS})
            row["caveats"] = cav
            row["note"] = ("no runs in the registry - external evaluation is "
                           "stage S10 and has not been run")
            rows.append(row)
            columns.append((ds, NA))
            continue
        protocols = sorted(set(sub["protocol"]),
                           key=lambda p: (PROTOCOL_ORDER.index(p)
                                          if p in PROTOCOL_ORDER else 99))
        for proto in protocols:
            columns.append((ds, proto))
            psub = sub[sub["protocol"] == proto]
            for fam in list(FAMILY_ORDER) + ["unassigned"]:
                fsub = psub[psub["family"] == fam]
                for variant in order_variants(fsub, fam, sort) \
                        if not fsub.empty else []:
                    vsub = fsub[fsub["variant"].astype(str) == variant]
                    row = {"dataset": ds, "protocol": proto,
                           "family": FAMILY_LABEL[fam], "variant": variant,
                           "folds": fold_cell(vsub["fold"])}
                    for m in T6_METRICS:
                        row[m] = mean_std_cell(vsub[m]) if m in vsub else NA
                    row["caveats"] = cav
                    row["note"] = ("" if key else UNKNOWN_DATASET_NOTE)
                    rows.append(row)

    long = pd.DataFrame(rows)

    # Wide: one column per dataset x protocol, one row per variant. Protocol is
    # a COLUMN here, not a row key as it is in the long form. Keying the row on
    # protocol instead would put the in-domain score and the zero-shot score of
    # the same variant on different rows, each blank where the other has a
    # number - which is the opposite of putting the datasets side by side. The
    # pair stays in the column header, so a zero-shot cell still cannot be read
    # as a fine-tuned one.
    wide_rows = []
    if not long.empty:
        keys = long[long["variant"].astype(str) != NA][
            ["family", "variant"]].drop_duplicates()
        for _, k in keys.iterrows():
            row = {"family": k.family, "variant": k.variant}
            for ds, proto in columns:
                hit = long[(long.dataset == ds) & (long.protocol == proto)
                           & (long.variant == k.variant)]
                row[f"macro_f1 {ds} [{proto}]"] = (hit.iloc[0]["macro_f1"]
                                                   if len(hit) else NA)
            wide_rows.append(row)
    wide = pd.DataFrame(wide_rows)

    for ds, meta in DATASETS.items():
        n = count_images(meta["root"])
        notes.append(f"{ds}: {meta['label']}, {meta['n_classes']} source "
                     f"classes, root {meta['root'] or NA}, images found on "
                     f"disk {n}.")
    resolved = {ds: key for ds in seen for _, key in [dataset_meta(ds)]
                if key is not None and key != ds}
    if resolved:
        notes.append("Datasets matched to their caveats by prefix: "
                     + ", ".join(f"{d} -> {k}" for d, k in resolved.items())
                     + ".")
    unknown = [ds for ds in seen if dataset_meta(ds)[1] is None]
    if unknown:
        notes.append(f"Datasets with NO declared caveats: {unknown}. "
                     f"{UNKNOWN_DATASET_NOTE}.")
    for ds, meta in DATASETS.items():
        for cid in meta["caveats"]:
            notes.append(f"[{cid}] {CAVEATS[cid]}")
    notes.append("Wide table compares macro-F1 only. Read it with the caveat "
                 "column of the long table: a zero-shot column and a "
                 "fine-tuned column answer different questions and are not "
                 "interchangeable.")
    return long, wide, notes, rule_rows


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

def render_text(frame, title, notes) -> str:
    out = [title, "-" * len(title)]
    out.append("(empty)" if frame.empty else frame.to_string(index=False))
    out += ["", *(f"  * {n}" for n in notes)]
    return "\n".join(out)


# The substitutions run in sequence and their replacements are themselves LaTeX,
# so a later rule would escape an earlier rule's output - the brace rule would
# turn \textbackslash{} into \textbackslash\{\}. Backslash and braces are
# therefore emitted as three control characters that nothing else can match, and
# expanded once at the end. Rules after the brace pair may emit real LaTeX,
# which is why $\pm$ and $\rightarrow$ sit at the bottom of the list.
_B, _L, _R = "\x00", "\x01", "\x02"
_TEX = (("\\", _B + "textbackslash" + _L + _R),
        ("{", _B + _L), ("}", _B + _R),
        ("^", _B + "textasciicircum" + _L + _R),
        ("~", _B + "textasciitilde" + _L + _R),
        ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
        ("±", r"$\pm$"), ("≥", r"$\ge$"), ("->", r"$\rightarrow$"))


def tex_escape(text) -> str:
    s = str(text)
    for a, b in _TEX:
        s = s.replace(a, b)
    return s.replace(_B, "\\").replace(_L, "{").replace(_R, "}")


def latex_table(frame, caption, label, notes=(), rule_rows=(),
                columns=None) -> str:
    """
    booktabs table. rule_rows get a \\midrule before them, which is how the
    family blocks stay visible once the family column is dropped for width.

    caption and notes are PLAIN TEXT and are escaped like every other cell -
    write "±", not "$\\pm$", or it comes out as literal dollar signs.
    """
    if frame.empty:
        return (f"% {label}: no rows\n\\begin{{table}}[t]\\centering\n"
                f"\\caption{{{tex_escape(caption)}}}\\label{{{label}}}\n"
                f"\\emph{{{NA}}}\n\\end{{table}}\n")
    cols = list(columns or frame.columns)
    align = "".join("r" if _numeric_col(frame[c]) else "l" for c in cols)
    head = " & ".join(LATEX_HEADER.get(c, tex_escape(c)) for c in cols)

    lines = [f"% generated by {rel(__file__)} - do not edit by hand",
             "\\begin{table}[t]", "\\centering", "\\footnotesize",
             f"\\caption{{{tex_escape(caption)}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             head + r" \\", "\\midrule"]
    for i, (_, r) in enumerate(frame.iterrows()):
        if i in rule_rows and i:
            lines.append("\\midrule")
        lines.append(" & ".join(tex_escape(r[c]) for c in cols) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    # Notes go in a minipage AFTER the tabular, not in a \multicolumn row inside
    # it. A p{\linewidth} cell in a table whose columns already span the text
    # width overfulls every note; a minipage wraps at the true line width and
    # keeps the booktabs rules the only horizontal lines in the table.
    if notes:
        lines.append("\\begin{minipage}{\\linewidth}\\scriptsize\\raggedright")
        lines += [tex_escape(n) + r"\par" for n in notes]
        lines.append("\\end{minipage}")
    lines += ["\\end{table}", ""]
    return "\n".join(lines)


def _numeric_col(series) -> bool:
    vals = [str(v) for v in series if str(v) not in ("", NA)]
    return bool(vals) and all(v[0].isdigit() or v[0] in "+-." for v in vals)


def write_table(frame, notes, out_dir, stem, caption, label,
                rule_rows=(), columns=None) -> list:
    """CSV plus LaTeX for one table. Returns the paths written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}.csv"
    tex_path = out_dir / f"{stem}.tex"
    frame.to_csv(csv_path, index=False)
    tex_path.write_text(latex_table(frame, caption, label, notes, rule_rows,
                                    columns))
    return [rel(csv_path), rel(tex_path)]


# --------------------------------------------------------------------------
# the entry point
# --------------------------------------------------------------------------

def build_all(variant="auto", dataset=MAIN_DATASET, sort="declared",
              out_dir=TABLES_DIR, registry_csv=REGISTRY_CSV,
              runs_dir=RUNS_DIR, quiet=False) -> dict:
    """Build T3, T4, T6, write CSV + LaTeX + the decisions JSON, print them."""
    df, prov = load_frame(registry_csv, runs_dir)
    floor = load_floor(df["image_root"] if "image_root" in df else [])

    if variant == "auto":
        variant, rule = pick_t3_variant(df) if not df.empty else (None, "no runs")
    else:
        rule = "chosen on the command line with --variant"
    written = []

    t3, n3 = build_t3(df, variant, dataset) if variant else \
        (pd.DataFrame(), [f"T3: {NA} - {rule}"])
    written += write_table(
        t3, n3, out_dir, f"T3_perclass_{variant or 'none'}",
        f"Per-class results for {variant} on {dataset}, mean ± std over "
        f"{N_FOLDS}-fold group-aware cross-validation.",
        f"tab:t3_perclass_{variant or 'none'}")

    t4, n4, r4 = build_t4(df, dataset, sort, floor)
    written += write_table(
        t4, n4, out_dir, "T4_overall_comparison",
        f"Overall comparison on {dataset}. The acquisition-confound floor is "
        "row one; families follow.", "tab:t4_overall", r4)

    t6, t6w, n6, r6 = build_t6(df, sort)
    written += write_table(
        t6, n6, out_dir, "T6_cross_dataset",
        "Cross-dataset results by dataset and evaluation protocol.",
        "tab:t6_cross_dataset", r6)
    # The wide table travels alone into the manuscript, so it carries the caveat
    # text and the dataset-resolution warnings rather than only the numbers.
    written += write_table(
        t6w, [n for n in n6 if n.startswith("[") or "caveats" in n], out_dir,
        "T6_cross_dataset_wide",
        "Macro-F1 by dataset and evaluation protocol, datasets side by side.",
        "tab:t6_wide")

    decisions = {
        "generated_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "generator": rel(__file__),
        "provenance": prov,
        "policies": {
            "metric_source": ("Outputs/runs/<run_id>/metrics.json, written once "
                              "by engine.run_writer.finish via "
                              "analysis.metrics.compute_all; no metric is "
                              "recomputed here"),
            "registry_vs_metrics_json": ("metrics.json wins: the registry "
                                         "rounds to 6 dp on write. "
                                         "Disagreements >5e-6 are listed under "
                                         "provenance.value_disagreements"),
            "significant_figures": 4,
            "dispersion": "sample standard deviation, ddof=1",
            "n_equals_1": "no std is printed; the cell is marked (n=1)",
            "missing_values": f"'{NA}' with a stated reason, never imputed",
            "runs_included": "status == 'ok' only",
            "class_order": list(CLASS_NAMES),
        },
        "families": {
            "source": "analysis.significance.FAMILIES",
            "declared": {k: list(v) for k, v in FAMILIES.items()},
            "expected_counts": {k: len(v) for k, v in FAMILIES.items()},
            "observed_counts": ({} if df.empty else
                                {k: int(df[df.family == k].variant.nunique())
                                 for k in list(FAMILY_ORDER) + ["unassigned"]}),
            "unassigned_variants": ([] if df.empty else sorted(
                set(df[df.family == "unassigned"].variant.astype(str)))),
            "within_family_order": ("declared order from FAMILIES, so the "
                                    "ablation ladder reads in sequence"
                                    if sort == "declared" else
                                    "descending mean macro_f1"),
        },
        "t3": {"variant": variant, "selection_rule": rule, "dataset": dataset,
               "macro_row": "read from metrics.json, not averaged from the "
                            "per-class rows"},
        "confound_floor": floor,
        "protocol_detection": {
            "why": ("contracts.REGISTRY_COLUMNS has no protocol column, so the "
                    "protocol is recovered from tokens in run_id, variant and "
                    "notes"),
            "tokens": {label: list(toks) for label, toks in PROTOCOL_TOKENS},
            "main_dataset_label": PROTOCOL_IN_DOMAIN,
            "fallback": PROTOCOL_UNKNOWN,
            "fallback_handling": ("kept as its own row, never merged with "
                                 "zero-shot or fine-tune"),
        },
        "datasets": {ds: {**meta, "caveats": list(meta["caveats"]),
                          "images_found_on_disk": count_images(meta["root"])}
                     for ds, meta in DATASETS.items()},
        "dataset_resolution": {
            "rule": ("exact key first, then the longest declared key the "
                     "dataset string starts with, so a fine-tune arm recording "
                     "'gastrovision_ft' still inherits GastroVision's caveats"),
            "observed": ({} if df.empty else
                         {ds: dataset_meta(ds)[1]
                          for ds in sorted({str(d) for d in df["dataset"]})}),
            "unresolved_handling": UNKNOWN_DATASET_NOTE,
        },
        "caveats": CAVEATS,
        "external_label_mapping": (
            "NOT decided in this module. The 27 GastroVision folders must be "
            "mapped onto the 5 contracts.CLASS_NAMES by the external-evaluation "
            "script, which owns that artifact; T6 rows are unquotable without "
            "it."),
        "tables_written": written,
    }
    dpath = Path(out_dir) / "table_decisions.json"
    dpath.write_text(json.dumps(decisions, indent=2, default=str) + "\n")
    written.append(rel(dpath))

    if not quiet:
        print(render_text(t3, f"T3 - per-class, {variant} on {dataset}", n3))
        print()
        print(render_text(t4, f"T4 - overall comparison on {dataset}", n4))
        print()
        print(render_text(t6, "T6 - cross-dataset", n6))
        print()
        print(render_text(t6w, "T6 (wide) - macro-F1 by dataset", []))
        print()
        for w in written:
            print(f"wrote {w}")
        for key in ("runs_missing_metrics_json", "run_dirs_without_registry_row",
                    "run_dirs_incomplete", "value_disagreements", "runs_not_ok"):
            if prov[key]:
                print(f"provenance - {key}: {prov[key]}")
    return {"t3": t3, "t4": t4, "t6": t6, "t6_wide": t6w,
            "decisions": decisions, "written": written}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="auto",
                    help="variant for T3; 'auto' picks the best macro-F1 in "
                         "the proposed family")
    ap.add_argument("--dataset", default=MAIN_DATASET,
                    help="dataset for T3 and T4 (T6 always covers all)")
    ap.add_argument("--sort", default="declared",
                    choices=("declared", "macro_f1"),
                    help="row order within a family")
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    ap.add_argument("--registry", type=Path, default=REGISTRY_CSV)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    build_all(a.variant, a.dataset, a.sort, a.out_dir, a.registry,
              a.runs_dir, a.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["build_all", "build_t3", "build_t4", "build_t6", "load_frame",
           "load_floor", "latex_table", "mean_std_cell", "variant_family",
           "detect_protocol", "CAVEATS", "DATASETS", "FAMILY_ORDER",
           "T4_METRICS", "T6_METRICS", "main"]
