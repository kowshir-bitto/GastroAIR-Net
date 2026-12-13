"""
R4 - confusion matrices for any variant on any dataset, one panel or a grid.

WHY BOTH THE PROPORTION AND THE RAW COUNT IN EVERY CELL. A row-normalised matrix
is the right thing to read - the diagonal is per-class recall and the rows are
comparable across classes of very different size - but on its own it hides how
much evidence each cell rests on. Pooled over the five folds, the Cancer row
holds 393 images (~79 per fold) against 1,223 for Polyp Normal (~244 per fold),
so a single misclassified Cancer image moves its row by 0.25 points while a
Polyp Normal cell barely twitches. Printing the count next to the proportion is
what stops a reader treating the two as equally reliable.

WHY POOLED BY DEFAULT. The folds partition the dataset, so concatenating the
five test sets counts each of the 4,598 images exactly once - it is a full
leave-one-fold-out prediction for every image, not an average of five summaries.
That is also why the pooled diagonal is the SUPPORT-WEIGHTED mean of the
per-fold recalls and not the plain mean; the check below uses that identity.
A single fold is still available (--folds 0) for a per-fold sanity check.

WHY THIS COLOURMAP. cividis by default: its lightness ramp is monotonic, so the
ordering of cells survives a greyscale print, and it is sequential, which is the
honest encoding for recall - a quantity with a floor at 0, a ceiling at 1 and no
meaningful midpoint. A diverging map (coolwarm, bwr, RdBu) would put its
lightest colour in the middle and invite the reader to see 0.5 as a neutral
point that means something. The check is measured, not asserted: cmap_report()
samples the map and refuses a non-monotonic lightness ramp, which is exactly the
property a diverging map fails.

WHY THE DIAGONAL IS CROSS-CHECKED. Every cell here is derived from probs.npy
with analysis.metrics.confusion, while the paper's per-class recalls come from
compute_all via metrics.json. Those are two paths to the same number, so they
are compared and the result is written to the sidecar - a figure that silently
disagreed with T3 would be the worst kind of error, invisible and published.

WHAT THIS SHOWS ON GASTROPATH. Pooled over the five folds the two dominant
off-diagonal cells are Gerd -> Gerd Normal (swin_tiny 16.0 %, 154/962) and
Polyp -> Polyp Normal (swin_tiny 14.6 %, 133/912) - both a lesion class
collapsing into the normal class of its own anatomy. They are found and
captioned at run time, never hard-coded, so the figure cannot go on asserting
this after the runs change; build_caption states the reading only for
highlighted cells that actually match LESION_TO_NORMAL.

    python Codes/src/viz/confusion.py --variants swin_tiny dap_air
    python Codes/src/viz/confusion.py --variants dap_air --folds 0
    python Codes/src/viz/confusion.py --variants dap_air --dataset gastrovision
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from analysis.metrics import confusion  # noqa: E402
from contracts import (CLASS_NAMES, NUM_CLASSES, PROJECT_ROOT,  # noqa: E402
                       RUNS_DIR, SPLITS_CSV)

DEFAULT_CMAP = "cividis"
FIG_DIR = PROJECT_ROOT / "Outputs" / "figures" / "results"

# Which normal class each lesion class shares an anatomy with. This is a claim
# about the clinician-defined taxonomy (PLAN.md 3.5), not something a confusion
# matrix can prove, so it is declared here, travels to the sidecar, and gates
# the interpretive sentence in the caption. Without the gate the caption would
# keep explaining the highlighted cells as "lesion into its own normal" even on
# a dataset or a re-run where the top cells crossed anatomies - which is how a
# figure ends up captioned with a finding it does not show.
LESION_TO_NORMAL = {"Gerd": "Gerd Normal", "Polyp": "Polyp Normal"}

# Anything a reviewer could challenge about a dataset travels with the figure
# rather than living in a comment. Keyed by the dataset token in the run_id.
DATASET_CAVEATS = {
    "gastropath": [
        "Main dataset, 4,598 images, frozen group-aware 5-fold CV in "
        "Data/splits/folds.csv; pseudo-groups bound near-duplicate leakage but "
        "no patient-level IDs exist, so patient-disjoint folds cannot be "
        "guaranteed (PLAN.md 3.2).",
    ],
    "gastrovision": [
        "The only external test set in this work. CLEANER, NOT UNSEEN: one of "
        "its two centres is Baerum Hospital, which is also the source of "
        "HyperKvasir, and HyperKvasir supplies the DAP pretraining checkpoint "
        "(Outputs/dap/swin_tiny_hyperkvasir.pt). No image-level overlap check "
        "has been run, so read 'unseen' as 'not a dataset known to contain the "
        "pretraining images'.",
        "All five CLASS_NAMES classes are mappable, but the 27-to-5 folder "
        "mapping is a methodological decision: read it from the mapping "
        "artifact written by the external-evaluation module, not from this "
        "figure.",
        "SITE-RESTRICTED CANCER: the Cancer class is mapped from colorectal "
        "cancer only, whereas GastroPath's Cancer class is not restricted to "
        "the colon. The Cancer row therefore tests a subset of that class.",
    ],
}


# --------------------------------------------------------------------------
# run discovery and pooling
# --------------------------------------------------------------------------

def find_run(variant: str, dataset: str, fold: int, seed: int,
             runs_dir=RUNS_DIR):
    """
    The run directory for one (variant, dataset, fold), or None.

    Globbed on the variant segment rather than built from a model name, because
    run_id is "{model}__{variant}__{dataset}__f{fold}__s{seed}" and the same
    variant label can appear under different model names - every rung of the
    ablation ladder (dap, air, cdc, dap_air) lives under model "gastroair". The
    surrounding "__" are load-bearing: without them "dap" would also match
    "dap_air".
    """
    runs_dir = Path(runs_dir)
    exact = sorted(runs_dir.glob(f"*__{variant}__{dataset}__f{fold}__s{seed}"))
    if exact:
        return exact[0]
    loose = sorted(runs_dir.glob(f"*__{variant}__{dataset}__f{fold}__s*"))
    if loose:
        print(f"    [note] {variant} fold {fold}: no seed {seed} run, using "
              f"{loose[0].name}")
        return loose[0]
    return None


def collect_variant(variant: str, dataset: str, folds, seed: int = 42,
                    runs_dir=RUNS_DIR) -> dict:
    """
    Per-sample predictions for one variant, concatenated over `folds`.

    Reads defensively. A run directory can exist with config.yaml and
    history.csv while probs.npy is still being written (a fold in flight) or
    left 0-byte by an interrupted run, and metrics.json is not proof the
    per-sample arrays are usable. Skipping such a fold loudly here beats an
    np.load crash - or worse, a matrix quietly built from four folds and
    captioned as five.
    """
    probs, labels, relpaths, used, skipped, per_fold, run_ids = (
        [], [], [], [], [], [], [])
    for fold in folds:
        run_dir = find_run(variant, dataset, fold, seed, runs_dir)
        if run_dir is None:
            skipped.append({"fold": int(fold), "reason": "no run directory"})
            continue
        try:
            p = np.load(run_dir / "probs.npy")
            lab = np.load(run_dir / "labels.npy")
        except Exception as exc:                                   # noqa: BLE001
            skipped.append({"fold": int(fold),
                            "reason": f"{type(exc).__name__} reading "
                                      f"probs/labels in {run_dir.name} - "
                                      f"re-run this fold to restore it"})
            print(f"    [skip] {run_dir.name}: {type(exc).__name__} reading "
                  f"probs/labels")
            continue
        if p.ndim != 2 or p.shape[1] != NUM_CLASSES or len(p) != len(lab):
            skipped.append({"fold": int(fold),
                            "reason": f"probs {p.shape} / labels {lab.shape} "
                                      f"not ({{N}}, {NUM_CLASSES}) / ({{N}},)"})
            continue

        probs.append(p)
        labels.append(lab.astype(np.int64))
        ids_csv = run_dir / "sample_ids.csv"
        if ids_csv.exists():
            relpaths += pd.read_csv(ids_csv)["relpath"].astype(str).tolist()
        met_path = run_dir / "metrics.json"
        if met_path.exists():
            met = json.loads(met_path.read_text())
            per_fold.append({
                "fold": int(fold),
                "recall": [met.get(f"recall_{k}") for k in range(NUM_CLASSES)],
                "support": [met.get(f"support_{k}") for k in range(NUM_CLASSES)],
            })
        used.append(int(fold))
        run_ids.append(run_dir.name)

    if not probs:
        return {"variant": variant, "dataset": dataset, "folds_used": [],
                "folds_skipped": skipped, "run_ids": [], "probs": None,
                "labels": None}

    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    dup = len(relpaths) - len(set(relpaths)) if relpaths else 0
    if dup:
        print(f"    WARNING {variant}: {dup} image(s) appear in more than one "
              f"fold's test set and are therefore counted more than once")
    return {"variant": variant, "dataset": dataset, "folds_used": used,
            "folds_skipped": skipped, "run_ids": run_ids, "probs": probs,
            "labels": labels, "n_images": int(len(labels)),
            "n_unique_relpaths": len(set(relpaths)) if relpaths else None,
            "n_duplicate_relpaths": int(dup), "per_fold": per_fold}


def matrices(panel: dict, normalise: str = "true") -> dict:
    """
    Counts, the row-normalised matrix and the display matrix for one panel.

    Nothing is normalised by hand here; confusion() is called once per view so
    the arithmetic is the library's. The single correction is the nan restore:
    sklearn pushes the division through np.nan_to_num, so a class with zero
    support comes back as a row of 0.0. "The model never recalls this class" and
    "this class is not in the dataset" are different claims, and an external set
    whose mapping leaves a class empty produces the second one, so it must not be
    drawn as a row of failures.

    row_normalised is kept whatever the display mode, because the recall cells
    are what the caption, the diagonal check and the sidecar all quote.
    """
    counts = confusion(panel["probs"], panel["labels"])
    support = counts.sum(axis=1)

    rown = np.asarray(confusion(panel["probs"], panel["labels"],
                                normalise="true"), dtype=np.float64).copy()
    rown[support == 0] = np.nan

    if normalise == "none":
        display = counts.astype(np.float64)
    elif normalise == "true":
        display = rown
    else:
        display = np.asarray(confusion(panel["probs"], panel["labels"],
                                       normalise=normalise),
                             dtype=np.float64).copy()
        if normalise == "pred":
            display[:, counts.sum(axis=0) == 0] = np.nan

    panel["counts"] = counts
    panel["row_normalised"] = rown
    panel["display"] = display
    panel["normalise"] = normalise
    panel["support"] = support
    panel["absent_classes"] = [CLASS_NAMES[k] for k in range(NUM_CLASSES)
                               if support[k] == 0]
    return panel


def diagonal_check(panel: dict, tol: float = 1e-6) -> dict:
    """
    The figure's diagonal against the recalls already stored in metrics.json.

    metrics.json holds compute_all's per-FOLD recalls, so the comparable
    quantity for a pooled matrix is the support-weighted mean of those recalls -
    pooling sums correct predictions and supports, which is that weighted mean
    exactly, not the plain mean of the five numbers. With one fold the two
    coincide and the comparison is direct. Rows the dataset has no images for
    are reported as "not available" rather than compared against nothing.
    """
    per = panel.get("per_fold") or []
    figure_recall = np.diag(panel["row_normalised"])

    out = {"source": "metrics.json recall_<k> (compute_all)",
           "identity": ("pooled recall == support-weighted mean of per-fold "
                        "recalls" if len(per) > 1 else
                        "single fold: direct comparison"),
           "tolerance": tol, "per_class": {}}
    if not per:
        out["ok"] = None
        out["note"] = ("not available: no metrics.json alongside the runs, so "
                       "the diagonal could not be cross-checked")
        return out

    rec = np.array([[np.nan if v is None else v for v in f["recall"]]
                    for f in per], dtype=np.float64)
    sup = np.array([[0 if v is None else v for v in f["support"]]
                    for f in per], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        stored = np.where(sup.sum(0) > 0, (rec * sup).sum(0) / sup.sum(0), np.nan)

    diffs = []
    for k, name in enumerate(CLASS_NAMES):
        entry = {"figure": None if np.isnan(figure_recall[k])
                 else round(float(figure_recall[k]), 6),
                 "metrics_json": None if np.isnan(stored[k])
                 else round(float(stored[k]), 6)}
        if entry["figure"] is None or entry["metrics_json"] is None:
            entry["diff"] = None
            entry["note"] = "not available: class absent from this dataset"
        else:
            entry["diff"] = round(entry["figure"] - entry["metrics_json"], 9)
            diffs.append(abs(entry["diff"]))
        out["per_class"][name] = entry

    out["max_abs_diff"] = max(diffs) if diffs else None
    out["ok"] = bool(diffs) and max(diffs) <= tol
    return out


def dominant_confusions(panels, top: int = 2):
    """
    The `top` largest off-diagonal cells, averaged over the panels shown.

    Averaged rather than taken per panel so every panel highlights the SAME
    cells: the point of the grid is to compare variants on one difficulty, and
    boxes that jump between panels would invite the reader to compare different
    cells. Data-driven rather than hard-coded so the highlight cannot silently
    keep pointing at yesterday's finding after the runs change.
    """
    stack = np.stack([p["row_normalised"] for p in panels])
    # A class absent from the dataset is nan in every panel, so it is filled
    # before averaging (np.nanmean warns on an all-nan slice) and then excluded
    # by the same -1 sentinel as the diagonal.
    absent = np.isnan(stack).all(axis=0)
    mean = np.nanmean(np.where(absent, 0.0, stack), axis=0)
    mean = np.where(absent | np.isnan(mean), -1.0, mean)
    np.fill_diagonal(mean, -1.0)
    flat = np.argsort(mean.ravel())[::-1][:top]
    return [(int(i // NUM_CLASSES), int(i % NUM_CLASSES)) for i in flat
            if mean.ravel()[i] > 0]


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------

def cmap_report(name: str, n: int = 32) -> dict:
    """
    Measure the colourmap's lightness ramp instead of trusting its reputation.

    sRGB relative luminance (Rec. 709 weights on linearised channels) sampled
    across the map. A monotonic ramp in either direction survives conversion to
    greyscale with the cell ordering intact; a diverging map is light in the
    middle and dark at both ends, so it fails this test - which makes one
    measurement cover both requirements on the colourmap at once.
    """
    rgb = plt.get_cmap(name)(np.linspace(0.0, 1.0, n))[:, :3]
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    steps = np.diff(y)
    return {
        "name": name,
        "luminance_at_min": round(float(y[0]), 4),
        "luminance_at_max": round(float(y[-1]), 4),
        "monotonic_lightness": bool((steps > 0).all() or (steps < 0).all()),
        "smallest_step": round(float(steps.min()), 5),
        "largest_step": round(float(steps.max()), 5),
        "sequential_because": ("recall is bounded in [0, 1] with no meaningful "
                              "midpoint, so a diverging map would invent one"),
    }


def _ink(rgba) -> str:
    """Black or white text, whichever the cell colour can carry."""
    r, g, b = rgba[:3]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in (r, g, b)]
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if y < 0.35 else "black"


def _use_brand_font():
    """
    Helvetica Neue, Arial fallback (BRAC typography) when either is installed.

    Neither ships on this machine, so the metric-compatible clones are used and
    the figure is not littered with matplotlib findfont warnings.
    """
    have = {f.name for f in font_manager.fontManager.ttflist}
    for family in ("Helvetica Neue", "Helvetica", "Arial", "Liberation Sans",
                   "Nimbus Sans"):
        if family in have:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [family] + list(
                plt.rcParams["font.sans-serif"])
            return family
    return None


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------

def _panel_title(panel: dict) -> str:
    folds = panel["folds_used"]
    span = (f"fold {folds[0]}" if len(folds) == 1
            else f"folds {min(folds)}-{max(folds)}" if folds == list(
                range(min(folds), max(folds) + 1))
            else "folds " + ",".join(str(f) for f in folds))
    return f"{panel['variant']}\n{span}, n={panel['n_images']:,}"


def fig_width(n_panels: int) -> float:
    """Figure width in inches: y-labels + n square panels + colourbar."""
    return 1.9 + 2.9 * n_panels


def caption_width(n_panels: int) -> int:
    """
    Characters per caption line for the figure this caption belongs to.

    Derived from the figure width rather than fixed, because the caption is
    drawn inside the figure: a hard-coded wrap that is fine for two panels
    overflows the canvas at one panel and leaves half the width empty at four.
    ~18.5 characters per inch is the measured average for this sans-serif at
    7.2 pt.
    """
    return int((fig_width(n_panels) - 0.25) * 18.5)


def draw(panels, normalise: str, cmap_name: str, highlight, caption: str):
    """One panel per variant, one shared colour scale, one shared colourbar."""
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("#d9d9d9")                # absent class: grey, not dark = 0
    if normalise == "none":
        vmax = max(float(np.nanmax(p["display"])) for p in panels)
        label = "images"
    else:
        vmax = 1.0                         # fixed, so panels stay comparable
        label = {"true": "recall (row-normalised)",
                 "pred": "precision (column-normalised)",
                 "all": "fraction of all images"}[normalise]

    n = len(panels)
    # The caption is drawn inside the figure, so its height has to be reserved
    # before the axes are placed: 7.2 pt at 1.45 linespacing is 0.145 in per
    # line, plus a bottom margin.
    cap_h = 0.152 * (caption.count("\n") + 1) + 0.30
    fig_w = fig_width(n)
    fig_h = 3.9 + cap_h
    fig, axes = plt.subplots(1, n, figsize=(fig_w, fig_h), squeeze=False)
    cap_frac = cap_h / fig_h
    # The colourbar gutter is a fixed number of INCHES, not a fixed fraction of
    # the width. A fraction that clears the tick labels in a two-panel grid
    # clips the rotated colourbar label in a one-panel figure, because the
    # canvas gets narrower but the text does not.
    cb_frac = 0.95 / fig_w

    im = None
    for ax, panel in zip(axes[0], panels):
        disp, counts = panel["display"], panel["counts"]
        im = ax.imshow(disp, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_title(_panel_title(panel), fontsize=9)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7.5)
        # The support belongs on the row label: it is what tells the reader that
        # the Cancer row is built from a fifth of the images the others are.
        ax.set_yticklabels([f"{c}\nn={int(s):,}" for c, s in
                            zip(CLASS_NAMES, panel["support"])], fontsize=7.5)
        ax.set_xlabel("predicted", fontsize=8.5)
        if panel is panels[0]:
            ax.set_ylabel("true", fontsize=8.5)

        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                v, c = disp[i, j], int(counts[i, j])
                if np.isnan(v):
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=7,
                            color="#555555")
                    continue
                ink = _ink(cmap(v / vmax if vmax else 0.0))
                if c == 0:
                    # An empty cell needs no two-line treatment; the proportion
                    # is 0 by definition and the ink is better spent elsewhere.
                    ax.text(j, i, "0", ha="center", va="center", fontsize=7,
                            color=ink, alpha=0.65)
                    continue
                boxed = (i, j) in highlight
                txt = f"{v:.0f}" if normalise == "none" else f"{v:.3f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.5,
                        color=ink, fontweight="bold" if boxed else "normal")
                if normalise != "none":
                    ax.text(j, i + 0.30, f"({c:,})", ha="center", va="center",
                            fontsize=6.8, color=ink, alpha=0.85)
                if boxed:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor=ink, linewidth=1.8))

    fig.tight_layout(rect=[0, cap_frac, 1.0 - cb_frac, 0.99])
    cax = fig.add_axes([1.0 - cb_frac + 0.16 / fig_w, cap_frac + 0.10,
                        0.14 / fig_w, 0.62 * (1 - cap_frac)])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.text(0.012, 0.012, caption, fontsize=7.2, va="bottom", ha="left",
             linespacing=1.45)
    return fig


def build_caption(panels, dataset: str, normalise: str, cmap_info: dict,
                  highlight, checks, width: int = 150) -> str:
    """
    The caption carries the dominant confusions the figure exists to show, plus
    every caveat that would otherwise have to be taken on trust.
    """
    kind = {"true": "Row-normalised (recall per class), raw counts in "
                    "parentheses",
            "pred": "Column-normalised (precision per class), raw counts in "
                    "parentheses",
            "all": "Normalised over all images, raw counts in parentheses",
            "none": "Raw counts"}[normalise]
    folds = panels[0]["folds_used"]
    pooled = ("pooled over folds "
              f"{min(folds)}-{max(folds)}, so each of the "
              f"{panels[0]['n_images']:,} images is counted exactly once"
              if len(folds) > 1 else f"fold {folds[0]} test split only")
    parts = [f"R4  Confusion matrices on {dataset}. {kind}; {pooled}. "
             f"Row labels carry each class's support."]

    if highlight:
        bits, own_normal = [], []
        for i, j in highlight:
            per = ", ".join(f"{p['variant']} {p['row_normalised'][i, j]:.1%}"
                            for p in panels)
            bits.append(f"{CLASS_NAMES[i]} -> {CLASS_NAMES[j]} ({per})")
            if LESION_TO_NORMAL.get(CLASS_NAMES[i]) == CLASS_NAMES[j]:
                own_normal.append(f"{CLASS_NAMES[i]} -> {CLASS_NAMES[j]}")
        parts.append(f"The dominant confusions, outlined above, are the "
                     f"{len(highlight)} largest off-diagonal cells averaged "
                     f"over the panels: " + "; ".join(bits) + ".")

        reading = ("the models separate the anatomy well and the "
                   "pathology-vs-normal decision within an anatomy poorly")
        if len(own_normal) == len(highlight):
            parts.append("Every one is a lesion class collapsing into the "
                         "normal class of the same anatomy rather than into an "
                         f"unrelated class - the central difficulty finding: "
                         f"{reading}.")
        elif own_normal:
            parts.append(f"Only {', '.join(own_normal)} is a lesion collapsing "
                         "into the normal class of the same anatomy; the rest "
                         f"cross anatomies, so \"{reading}\" does not on its "
                         "own describe this figure.")
        else:
            parts.append("None is a lesion collapsing into the normal class of "
                         "the same anatomy, so the difficulty finding measured "
                         f"on gastropath - {reading} - is not what this figure "
                         "shows.")

    absent = sorted({c for p in panels for c in p["absent_classes"]})
    if absent:
        parts.append(f"Grey 'n/a' rows ({', '.join(absent)}) have zero support "
                     "in this dataset: recall is undefined there, not zero.")

    skipped = [(p["variant"], s) for p in panels for s in p["folds_skipped"]]
    if skipped:
        parts.append("Folds excluded: " + "; ".join(
            f"{v} fold {s['fold']} ({s['reason']})" for v, s in skipped)
            + ". The panel covers only the folds listed in its title.")

    bad = [v for v, c in checks.items() if c.get("ok") is False]
    unknown = [v for v, c in checks.items() if c.get("ok") is None]
    if bad:
        parts.append(f"WARNING: the drawn diagonal disagrees with metrics.json "
                     f"for {', '.join(bad)} - do not publish this panel until "
                     f"that is resolved.")
    elif not unknown:
        parts.append("Diagonal verified against the per-class recalls in "
                     "metrics.json (compute_all) for every panel.")

    parts.append(f"Colour: {cmap_info['name']}, sequential with a monotonic "
                 f"lightness ramp, so cell ordering survives greyscale print; "
                 f"the scale is shared by all panels and fixed to "
                 f"[0, {'max count' if normalise == 'none' else '1'}].")
    for note in DATASET_CAVEATS.get(dataset, []):
        parts.append(note)

    wrapped = [textwrap.fill(p, width) for p in parts]
    return "\n".join(wrapped)


# --------------------------------------------------------------------------
# text output
# --------------------------------------------------------------------------

def print_matrix(panel: dict) -> None:
    head = "".join(f"{c[:11]:>12}" for c in CLASS_NAMES)
    print(f"\n  {panel['variant']}  (folds {panel['folds_used']}, "
          f"n={panel['n_images']:,})")
    print(f"  {'true \\ pred':<14}{head}      recall")
    for i, name in enumerate(CLASS_NAMES):
        row = "".join(f"{int(panel['counts'][i, j]):>12,}"
                      for j in range(NUM_CLASSES))
        sup = int(panel["support"][i])
        rec = panel["row_normalised"][i, i]
        cell = "     n/a" if np.isnan(rec) else f"{rec:>8.4f}"
        print(f"  {name:<14}{row}{cell}   (n={sup:,})")
    mode = panel.get("normalise", "true")
    if mode == "none":
        # The display matrix IS the count block above; printing it twice would
        # suggest two different quantities were computed.
        return
    print("  " + {"true": "row-normalised (recall)",
                  "pred": "column-normalised (precision)",
                  "all": "normalised over all images"}[mode] + ":")
    for i, name in enumerate(CLASS_NAMES):
        cells = "".join("         n/a" if np.isnan(v) else f"{v:>12.4f}"
                        for v in np.asarray(panel["display"][i], dtype=float))
        print(f"  {name:<14}{cells}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["swin_tiny", "dap_air"],
                    help="one panel each, side by side on a shared scale")
    ap.add_argument("--dataset", default="gastropath",
                    help="dataset token in the run_id")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                    help="folds to pool; a single value gives one fold")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--normalise", default="true",
                    choices=["true", "pred", "all", "none"],
                    help="'true' is row-normalised recall, the default")
    ap.add_argument("--cmap", default=DEFAULT_CMAP)
    ap.add_argument("--allow-any-cmap", action="store_true",
                    help="skip the greyscale/lightness guard on --cmap")
    ap.add_argument("--top-confusions", type=int, default=2,
                    help="how many off-diagonal cells to outline")
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--out", type=Path, default=None,
                    help="figure path; the sidecar JSON reuses its stem")
    args = ap.parse_args()

    cmap_info = cmap_report(args.cmap)
    if not cmap_info["monotonic_lightness"] and not args.allow_any_cmap:
        print(f"error: colourmap '{args.cmap}' does not have a monotonic "
              f"lightness ramp (luminance {cmap_info['luminance_at_min']} -> "
              f"{cmap_info['luminance_at_max']}, smallest step "
              f"{cmap_info['smallest_step']}).\n"
              "  It is either diverging or cyclic, so it implies a meaningful "
              "midpoint on a purely positive quantity and loses cell ordering "
              f"in greyscale print. Use {DEFAULT_CMAP}, or pass "
              "--allow-any-cmap if this is a deliberate exception.",
              file=sys.stderr)
        return 2

    font = _use_brand_font()
    print(f"R4 confusion: {args.dataset}, variants {args.variants}, folds "
          f"{args.folds}, normalise={args.normalise}, cmap={args.cmap}"
          f"{'' if font is None else f', font {font}'}")

    panels, checks = [], {}
    for variant in args.variants:
        panel = collect_variant(variant, args.dataset, args.folds, args.seed)
        if panel["probs"] is None:
            print(f"  {variant}: not available - no usable run for dataset "
                  f"'{args.dataset}' folds {args.folds}. "
                  f"{[s['reason'] for s in panel['folds_skipped']] or 'no runs found'}")
            continue
        matrices(panel, args.normalise)
        checks[variant] = diagonal_check(panel)
        panels.append(panel)
        print(f"  {variant}: {len(panel['folds_used'])} fold(s), "
              f"{panel['n_images']:,} predictions, "
              f"{panel['n_unique_relpaths'] or 'unknown'} unique images")

    if not panels:
        print(f"error: nothing to plot for dataset '{args.dataset}'. Runs are "
              f"named {{model}}__{{variant}}__{args.dataset}__f{{fold}}__s{{seed}} "
              f"under {RUNS_DIR.relative_to(PROJECT_ROOT)}; if the external "
              "evaluation has not been run yet, this figure is not available "
              "for that dataset.", file=sys.stderr)
        return 1

    # Pooling all five folds of the main dataset must reproduce the dataset
    # exactly once; anything else means a fold is missing or overlapping.
    if args.dataset == "gastropath" and len(args.folds) == 5:
        n_split = len(SPLITS_CSV.read_text().strip().splitlines()) - 1
        for p in panels:
            if p["n_images"] != n_split:
                print(f"  WARNING {p['variant']}: pooled {p['n_images']:,} "
                      f"predictions but {SPLITS_CSV.name} has {n_split:,} rows")

    highlight = dominant_confusions(panels, args.top_confusions)
    for panel in panels:
        print_matrix(panel)
        chk = checks[panel["variant"]]
        verdict = ({True: "matches", False: "DISAGREES WITH", None: "not "
                    "checked against"}[chk["ok"]])
        diff = chk.get("max_abs_diff")
        print(f"  diagonal {verdict} metrics.json"
              + (f" (max abs diff {diff:.2e}, {chk['identity']})"
                 if diff is not None else f" ({chk.get('note', '')})"))

    print("\n  outlined cells (largest off-diagonal, averaged over panels):")
    for i, j in highlight:
        per = "  ".join(
            f"{p['variant']} {p['row_normalised'][i, j]:.1%} "
            f"({int(p['counts'][i, j]):,}/{int(p['support'][i]):,})"
            for p in panels)
        print(f"    {CLASS_NAMES[i]} -> {CLASS_NAMES[j]}:  {per}")
    for note in DATASET_CAVEATS.get(args.dataset, []):
        print(f"\n  caveat [{args.dataset}]: {textwrap.fill(note, 110, subsequent_indent='    ')}")

    caption = build_caption(panels, args.dataset, args.normalise, cmap_info,
                            highlight, checks, caption_width(len(panels)))
    fig = draw(panels, args.normalise, args.cmap, highlight, caption)

    stem = (f"R4_confusion_{args.dataset}_"
            + "_".join(args.variants)
            + ("_pooled" if len(args.folds) > 1 else f"_f{args.folds[0]}")
            + ("" if args.normalise == "true" else f"_{args.normalise}"))
    out = args.out or (FIG_DIR / f"{stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)

    # The sidecar is the machine-readable record of every decision the figure
    # embodies - label order, which folds went in, the colourmap guard, the
    # diagonal cross-check - so a reviewer can audit the figure without
    # re-reading this script.
    sidecar = {
        "figure": out.name,
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "class_order": list(CLASS_NAMES),
        "class_order_source": "contracts.CLASS_NAMES; row/column index = "
                              "position in this tuple, never sorted()",
        "normalise": args.normalise,
        "folds_requested": list(args.folds),
        "seed": args.seed,
        "colourmap": cmap_info,
        "matrix_source": "analysis.metrics.confusion on the pooled probs.npy / "
                         "labels.npy; no metric is recomputed here",
        "dominant_confusions": [
            {"rank": r + 1, "true": CLASS_NAMES[i], "pred": CLASS_NAMES[j],
             "is_lesion_into_own_normal":
                 LESION_TO_NORMAL.get(CLASS_NAMES[i]) == CLASS_NAMES[j],
             "per_variant": {p["variant"]:
                             round(float(p["row_normalised"][i, j]), 6)
                             for p in panels}}
            for r, (i, j) in enumerate(highlight)],
        "lesion_to_normal_pairing": {
            "mapping": dict(LESION_TO_NORMAL),
            "why": "a claim about the clinician-defined taxonomy (PLAN.md 3.5), "
                   "not something the matrix proves; it only decides whether "
                   "the caption may call a highlighted cell a lesion "
                   "collapsing into the normal class of its own anatomy"},
        "caveats": DATASET_CAVEATS.get(args.dataset,
                                       ["no caveats recorded for this dataset"]),
        "caption": caption,
        "panels": [{
            "variant": p["variant"],
            "run_ids": p["run_ids"],
            "folds_used": p["folds_used"],
            "folds_skipped": p["folds_skipped"],
            "n_images": p["n_images"],
            "n_unique_relpaths": p["n_unique_relpaths"],
            "n_duplicate_relpaths": p["n_duplicate_relpaths"],
            "support": {CLASS_NAMES[k]: int(p["support"][k])
                        for k in range(NUM_CLASSES)},
            "counts": p["counts"].astype(int).tolist(),
            # null, not 0, where the class is absent - see matrices().
            "row_normalised": [[None if np.isnan(v) else round(float(v), 6)
                                for v in row] for row in p["row_normalised"]],
            "diagonal_check": checks[p["variant"]],
        } for p in panels],
    }
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"\nwrote {out}\nwrote {json_path}")
    return 0


__all__ = ["collect_variant", "matrices", "diagonal_check", "find_run",
           "dominant_confusions", "cmap_report", "draw", "build_caption",
           "print_matrix", "fig_width", "caption_width", "main",
           "LESION_TO_NORMAL", "DATASET_CAVEATS"]

if __name__ == "__main__":
    raise SystemExit(main())
