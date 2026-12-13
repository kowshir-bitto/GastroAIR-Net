"""
Training-dynamics figures, rendered from the stored Outputs/runs/*/history.csv.

Three figure types, one per --figure value:
    (a) loss    train objective vs validation loss per epoch, mean across folds
                with a spread band, one panel per variant
    (b) valf1   validation macro-F1 per epoch, per fold, with the selected best
                epoch marked
    (c) grid    small multiples: every variant on identical axes, so the shapes
                are comparable at a glance

WHY THIS FIGURE EXISTS AT ALL. Every model in this project got the same budget -
60 epochs, early-stopping patience 15 (PLAN.md 3.9) - and that cap binds
unevenly. swin_tiny/swin_tiny run to the wall with the best epoch still in the
last patience window, while efficientnet_b0 and vit_small stop in the thirties.
The obvious reviewer objection is "your baseline was under-trained, so the
proposed model only wins because the baseline never converged". A curve that
shows the cap, shows which runs hit it, and shows which were still improving
when they hit it answers that objection with the training log instead of prose.
So the cap is drawn, the runs that reached it are counted in the panel, and the
per-run flags land in a machine-readable sidecar.

WHAT THE VALIDATION "LOSS" IS. The trainer never logs a val_loss. The only
validation-side loss in history.csv is val_nll, the validation negative
log-likelihood, so that is what panel (a) plots - stated in the figure, not just
here, because for two loss families the train curve and the val curve are not
the same functional form:
    weighted_ce      train_loss == train_ce, directly comparable to val_nll
    cdc              train_loss is cost-weighted, so train_ce is drawn dashed as
                     the comparable line
    cost_evidential  no CE is logged at all; the train curve is the evidential
                     objective and its level must NOT be read against val_nll
Columns are discovered per run rather than assumed, and whatever extra
components a loss logs (train_kl, train_cost, train_margin, ...) are drawn as
thin dotted lines when they fit the panel's scale.

SHORT RUNS ARE NOT PADDED. Early stopping means folds end at different epochs.
The mean at epoch e is over exactly the folds that reached epoch e, the number of
contributing folds is written to the sidecar CSV for every plotted point, and the
region where fewer than all folds remain is shaded so the tail is never mistaken
for a five-fold mean.

THE OTHER OBJECTION PANEL (a) INVITES. On this dataset val_nll bottoms out in the
first ten epochs and then drifts flat while train_loss keeps falling, which looks
like "you trained 50 epochs past convergence". It is not, and the sidecar says so
with numbers: the checkpoint is selected on val_macro_f1, whose mean peak is tens
of epochs later than the val_nll minimum (measured, per variant, under
selection_disagreement). NLL punishes growing confidence; the ranking that
confidence induces goes on improving. The val_nll minimum is marked in panel (a)
so the two claims sit in the same picture.

Outputs are RESULTS, not smoke tests: nothing is trained or re-inferred here, the
figures are a rendering of history.csv files that already exist.
    Outputs/figures/results/curves_{a,b,c}_*__<tag>.png
    Outputs/tables/training_dynamics__<tag>.json          every decision below
    Outputs/tables/training_dynamics_epoch_support__<tag>.csv   every plotted point

    python Codes/src/viz/curves.py --variants swin_tiny dap_air swin_tiny
    python Codes/src/viz/curves.py --variants all --figure all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from contracts import PROJECT_ROOT, RUNS_DIR  # noqa: E402

EPOCH_COL = "epoch"
TRAIN_LOSS_COL = "train_loss"          # the objective actually minimised
COMPARABLE_TRAIN_COL = "train_ce"      # same functional form as val_nll
VAL_LOSS_COL = "val_nll"               # the only validation-side loss logged
SELECT_COL = "val_macro_f1"            # the checkpoint selection metric
BEST_FLAG_COL = "is_best"

# Fallbacks only. The per-run config.yaml is authoritative for both; a run whose
# config is missing is reported as such rather than silently assumed to be 60/15.
DEFAULT_BUDGET = 60
DEFAULT_PATIENCE = 15

# train_* columns that are not losses. train_acc is in [0, 1] so it would fit a
# loss axis without complaint and mean nothing there.
NOT_A_LOSS = {TRAIN_LOSS_COL, "train_acc"}

RUN_ID_RE = re.compile(r"^(?P<model>.+?)__(?P<variant>.+)__(?P<dataset>[^_]+)"
                       r"__f(?P<fold>\d+)__s(?P<seed>\d+)$")


# --------------------------------------------------------------------------
# discovery
# --------------------------------------------------------------------------

def _finite(value):
    """A json-safe float, or None. NaN in a json file is not valid json."""
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _relative(path):
    """Paths in the sidecar stay relative to PROJECT_ROOT so the tree can move."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def parse_run_id(name):
    """(model, variant, dataset, fold, seed) or None if the name is not a run id."""
    m = RUN_ID_RE.match(name)
    if not m:
        return None
    return (m["model"], m["variant"], m["dataset"], int(m["fold"]),
            int(m["seed"]))


def discover_variants(runs_dir, dataset, seed):
    """Variant names present on disk, ordered by fold count then name."""
    found = {}
    for path in sorted(Path(runs_dir).glob("*")):
        parsed = parse_run_id(path.name)
        if not parsed or not path.is_dir():
            continue
        _, variant, ds, fold, sd = parsed
        if ds != dataset or sd != seed:
            continue
        found.setdefault(variant, set()).add(fold)
    return sorted(found, key=lambda v: (-len(found[v]), v))


def load_run(run_dir):
    """
    One run's history plus the budget facts needed to judge it.

    The selected epoch comes from the trainer's own is_best flag - the LAST row
    carrying it - rather than from a fresh argmax, so the marked epoch is the one
    whose weights are in checkpoint.pt even if a later epoch ties. argmax on
    SELECT_COL is the documented fallback and the rule used is recorded per run.
    """
    parsed = parse_run_id(run_dir.name)
    hist = run_dir / "history.csv"
    if not hist.exists():
        return None, f"{run_dir.name}: no history.csv"
    df = pd.read_csv(hist)
    if EPOCH_COL not in df.columns or df.empty:
        return None, f"{run_dir.name}: history.csv has no usable {EPOCH_COL} column"

    budget, patience, cfg_source = DEFAULT_BUDGET, DEFAULT_PATIENCE, "default"
    cfg_path = run_dir / "config.yaml"
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        budget = int(cfg.get("epochs", DEFAULT_BUDGET))
        patience = int(cfg.get("early_stop_patience", DEFAULT_PATIENCE))
        loss_name = ((cfg.get("loss") or {}).get("name") or "not available")
        cfg_source = "config.yaml"
    else:
        loss_name = "not available"

    best_epoch, rule = None, "not available"
    if BEST_FLAG_COL in df.columns:
        flagged = df.index[df[BEST_FLAG_COL].fillna(0).astype(float) > 0]
        if len(flagged):
            best_epoch = int(df.loc[flagged[-1], EPOCH_COL])
            rule = f"last {BEST_FLAG_COL}=1 row"
    if best_epoch is None and SELECT_COL in df.columns and df[SELECT_COL].notna().any():
        best_epoch = int(df.loc[df[SELECT_COL].idxmax(), EPOCH_COL])
        rule = f"argmax {SELECT_COL} (fallback)"

    last_epoch = int(df[EPOCH_COL].max())
    epochs_run = len(df)
    # Judge the cap on the epoch INDEX, not the row count: a resumed or
    # double-logged run has more rows than epochs, and the question here is
    # "did training reach the last allowed epoch", which only the index answers.
    hit_cap = (last_epoch + 1) >= budget
    stalled = None if best_epoch is None else last_epoch - best_epoch
    # Patience never fired => the run was still improving inside its last
    # patience window and the cap, not convergence, ended it. When stalled
    # equals patience exactly the two stopping rules coincide at the same epoch,
    # and the honest label is "patience fired", so the test is strict.
    still_improving = bool(hit_cap and stalled is not None and stalled < patience)

    return {
        "run_id": run_dir.name,
        "model": parsed[0] if parsed else "not available",
        "fold": parsed[3] if parsed else -1,
        "loss": loss_name,
        "history": df,
        "columns": list(df.columns),
        "epochs_run": epochs_run,
        "last_epoch": last_epoch,
        "best_epoch": best_epoch,
        "best_val_macro_f1": _finite(df[SELECT_COL].max()
                                     if SELECT_COL in df.columns else None),
        "selection_rule": rule,
        "budget": budget,
        "patience": patience,
        "budget_source": cfg_source,
        "hit_cap": bool(hit_cap),
        "stalled_epochs": stalled,
        "still_improving_at_stop": still_improving,
    }, None


def collect(variant, runs_dir, dataset, seed):
    """Every readable run for one variant, one per fold, plus skip reasons."""
    runs, notes = [], []
    seen_folds = {}
    for path in sorted(Path(runs_dir).glob(f"*__{variant}__{dataset}__f*__s{seed}")):
        parsed = parse_run_id(path.name)
        if not parsed or parsed[1] != variant:
            continue
        fold = parsed[3]
        if fold in seen_folds:
            notes.append(f"{path.name}: duplicate of fold {fold} already taken "
                         f"from {seen_folds[fold]}; ignored")
            continue
        run, why = load_run(path)
        if run is None:
            notes.append(why)
            continue
        seen_folds[fold] = path.name
        runs.append(run)
    runs.sort(key=lambda r: r["fold"])
    return runs, notes


# --------------------------------------------------------------------------
# per-epoch aggregation across folds
# --------------------------------------------------------------------------

def across_folds(runs, column):
    """
    Mean, sd and contributing-fold count per epoch for one column.

    Aligned on the epoch value, never on row position, and no fold is extended
    past its own last epoch: a fold that stopped at 27 contributes nothing to
    epoch 28, so the mean there is over the folds that got that far. sd needs two
    folds; with fewer it is nan and the band is simply not drawn.
    """
    series = [r["history"].set_index(EPOCH_COL)[column].dropna()
              for r in runs if column in r["history"].columns]
    series = [s for s in series if len(s)]
    if not series:
        return None
    wide = pd.concat(series, axis=1).sort_index()
    return pd.DataFrame({
        EPOCH_COL: wide.index.to_numpy(),
        "mean": wide.mean(axis=1, skipna=True).to_numpy(),
        "sd": wide.std(axis=1, ddof=1, skipna=True).to_numpy(),
        "n_folds": wide.notna().sum(axis=1).to_numpy(),
    })


def component_columns(runs):
    """
    Extra train-side series this variant logs, in first-seen order.

    Discovered, not listed: the evidential loss logs train_err/var/kl/kl_w/cost/u
    and cdc logs train_cost_ce/mean_cost_w/margin, and a future loss will log
    something else again. Anything val_* is excluded - those are metrics, and the
    validation curve in panel (a) is deliberately just val_nll.
    """
    cols = []
    for r in runs:
        for c in r["history"].columns:
            if (c.startswith("train_") and c not in NOT_A_LOSS
                    and c != COMPARABLE_TRAIN_COL and c not in cols):
                cols.append(c)
    return cols


def comparability(runs):
    """How panel (a)'s two curves relate, per variant. See the module docstring."""
    have_ce = any(COMPARABLE_TRAIN_COL in r["history"].columns for r in runs)
    if not have_ce:
        return ("not_comparable",
                f"no {COMPARABLE_TRAIN_COL} logged; the train curve is this "
                f"loss's own objective and its level is not comparable to "
                f"{VAL_LOSS_COL}")
    same = []
    for r in runs:
        h = r["history"]
        if COMPARABLE_TRAIN_COL not in h.columns or TRAIN_LOSS_COL not in h.columns:
            continue
        a = h[TRAIN_LOSS_COL].to_numpy(dtype=float)
        b = h[COMPARABLE_TRAIN_COL].to_numpy(dtype=float)
        same.append(bool(np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)))
    if same and all(same):
        return ("same_objective",
                f"{TRAIN_LOSS_COL} == {COMPARABLE_TRAIN_COL}, same form as "
                f"{VAL_LOSS_COL}")
    return ("via_train_ce",
            f"{TRAIN_LOSS_COL} is not cross-entropy; {COMPARABLE_TRAIN_COL} "
            f"(dashed) is the curve comparable to {VAL_LOSS_COL}")


def _argbest(agg, want_max):
    """(epoch, value, folds behind it) at the best point of an aggregated curve."""
    if agg is None:
        return None
    values = agg["mean"].to_numpy(dtype=float)
    if not np.isfinite(values).any():
        return None
    i = int(np.nanargmax(values) if want_max else np.nanargmin(values))
    return {"epoch": int(agg[EPOCH_COL].to_numpy()[i]),
            "value": _finite(values[i]),
            "n_folds_at_epoch": int(agg["n_folds"].to_numpy()[i])}


def selection_disagreement(runs):
    """
    Where the validation LOSS bottoms out versus where the SELECTION metric
    peaks, both on the across-fold mean curve.

    Panel (a) invites an obvious objection: val_nll stops falling early, so why
    keep training? Because the checkpoint is chosen on val_macro_f1, and the two
    need not agree - NLL punishes growing confidence even while the ranking that
    confidence induces keeps improving. The gap is measured here rather than
    argued, and n_folds_at_epoch is carried alongside because the late epochs are
    averaged over fewer folds and an extremum landing there is weaker evidence.
    """
    loss_at = _argbest(across_folds(runs, VAL_LOSS_COL), want_max=False)
    select_at = _argbest(across_folds(runs, SELECT_COL), want_max=True)
    gap = (None if loss_at is None or select_at is None
           else select_at["epoch"] - loss_at["epoch"])
    return {
        "min_mean_val_loss": loss_at or "not available",
        "max_mean_select_metric": select_at or "not available",
        "gap_epochs": gap,
        "note": (f"epochs of the best mean {VAL_LOSS_COL} and the best mean "
                 f"{SELECT_COL}. Selection uses {SELECT_COL}, so a positive gap "
                 f"means training past the {VAL_LOSS_COL} minimum was not wasted."),
    }


# --------------------------------------------------------------------------
# shared drawing pieces
# --------------------------------------------------------------------------

# Rough advance width of DejaVu Sans, in characters per inch per point of font
# size. Only used to wrap text to a width, so an approximation is enough.
CHARS_PER_INCH_AT_1PT = 130.0


def _wrap_to(text, inches, fontsize, min_chars=32):
    """Wrap each line of `text` to roughly `inches` at `fontsize`."""
    width = max(min_chars, int(inches * CHARS_PER_INCH_AT_1PT / fontsize))
    return "\n".join(textwrap.fill(line, width) for line in text.split("\n"))


def panel_grid(n, per_w=4.6, per_h=3.5, ncols=None, **kw):
    """
    (figure, flat axes, total panel height in inches) for n panels.

    The figure is created at the panel height only; save_panels grows it to make
    room for the suptitle once that title has been wrapped and its line count is
    known. Reserving the strip up front cannot work, because how many lines the
    title needs depends on the figure width it is being wrapped to.
    """
    ncols = ncols or min(3, max(1, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(per_w * ncols, per_h * nrows),
                             squeeze=False, **kw)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat, per_h * nrows


def save_panels(fig, panel_inches, title, out_path, dpi, fontsize=9):
    """
    Wrap the suptitle to the figure's own width, grow the figure to fit it, lay
    out below it, write.

    Wrapping is what keeps a narrow render honest. bbox_inches="tight" will not
    clip a suptitle, so an unwrapped one-line title on a single-panel figure
    silently widens the saved image to the width of the text and leaves the panel
    marooned in the middle of a mostly empty strip.
    """
    wrapped = _wrap_to(title, fig.get_figwidth(), fontsize)
    strip = 0.19 * (wrapped.count("\n") + 1) + 0.16
    fig.set_figheight(panel_inches + strip)
    fig.tight_layout(rect=[0, 0, 1, 1.0 - strip / (panel_inches + strip)])
    # After tight_layout, and anchored va="top" at y=1, so the title sits against
    # the top edge of the strip rather than floating in the middle of it.
    fig.suptitle(wrapped, fontsize=fontsize, y=1.0, va="top")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def draw_budget(ax, runs, patience_window=False):
    """
    The epoch cap, plus how many folds reached it and how many were still
    improving when they did.

    Drawn at the last ALLOWED epoch index (budget - 1) because history.csv
    numbers epochs from 0, so a 60-epoch budget ends at epoch 59.

    patience_window additionally shades the last `patience` epochs before the
    cap. That band is what turns "still improving" from a claim in the caption
    into something a reader can check: a selected epoch (the star in panel b)
    landing inside it means early stopping never fired, so the budget ended the
    run rather than convergence.
    """
    budgets = sorted({r["budget"] for r in runs})
    for budget in budgets:
        ax.axvline(budget - 1, color="#c0392b", lw=1.1, ls="--", zorder=1)
    if patience_window:
        for budget, patience in sorted({(r["budget"], r["patience"])
                                        for r in runs}):
            ax.axvspan(budget - 1 - patience, budget - 1, color="#c0392b",
                       alpha=0.07, lw=0, zorder=0)
    hit = sum(r["hit_cap"] for r in runs)
    climbing = sum(r["still_improving_at_stop"] for r in runs)
    label = (f"{'/'.join(str(b) for b in budgets)}-ep cap: {hit}/{len(runs)} hit"
             f", {climbing} still climbing")
    ax.text(0.02, 0.985, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.5, color="#c0392b",
            bbox=dict(fc="white", ec="#c0392b", lw=0.5, alpha=0.85, pad=1.6))


def shade_partial(ax, support):
    """
    Grey out the epochs where folds have started dropping out.

    Without this the right-hand tail of a mean curve looks like a five-fold mean
    when it can be one fold, which is exactly the kind of quiet inflation this
    figure is meant to prevent.
    """
    if support is None or not len(support):
        return
    n = support["n_folds"].to_numpy()
    if n.max() <= 1 or n.min() == n.max():
        return
    below = support[EPOCH_COL].to_numpy()[n < n.max()]
    if not len(below):
        return
    start = below.min() - 0.5
    ax.axvspan(start, support[EPOCH_COL].max() + 0.5, color="0.6", alpha=0.16,
               lw=0, zorder=0)
    ax.axvline(start, color="0.45", lw=0.7, ls=":", zorder=1)
    # Rotated and hugging the boundary line: this span sits at the right-hand
    # edge, where a horizontal label would either run off the axes or land under
    # the legend.
    ax.text(start, 0.03, f"< {int(n.max())} folds  ", rotation=90,
            transform=ax.get_xaxis_transform(), fontsize=5.5, color="0.35",
            ha="right", va="bottom")


def band(ax, agg, colour, label, ls="-", lw=1.6, alpha=0.18):
    lo = agg["mean"] - agg["sd"]
    hi = agg["mean"] + agg["sd"]
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        ax.fill_between(agg[EPOCH_COL][ok], lo[ok], hi[ok], color=colour,
                        alpha=alpha, lw=0, zorder=2)
    ax.plot(agg[EPOCH_COL], agg["mean"], color=colour, lw=lw, ls=ls,
            label=label, zorder=3)


# --------------------------------------------------------------------------
# figure (a) - train objective vs validation loss
# --------------------------------------------------------------------------

def figure_loss(per_variant, out_path, dpi):
    names = list(per_variant)
    fig, axes, panel_h = panel_grid(len(names))
    omitted = {}

    for ax, variant in zip(axes, names):
        runs = per_variant[variant]["runs"]
        kind, note = per_variant[variant]["comparability"]
        train = across_folds(runs, TRAIN_LOSS_COL)
        val = across_folds(runs, VAL_LOSS_COL)
        shade_partial(ax, train if train is not None else val)

        if train is not None:
            band(ax, train, "#1f77b4", f"train ({TRAIN_LOSS_COL})")
        if val is not None:
            band(ax, val, "#d62728", f"val ({VAL_LOSS_COL})")
        if kind == "via_train_ce":
            ce = across_folds(runs, COMPARABLE_TRAIN_COL)
            if ce is not None:
                band(ax, ce, "#1f77b4", f"train ({COMPARABLE_TRAIN_COL})",
                     ls="--", lw=1.2, alpha=0.10)

        # The val-loss minimum, marked because the reader's next question after
        # seeing the curves separate is "why did you not stop here?" - and the
        # answer is the selection metric, whose own peak is in the sidecar.
        disagree = per_variant[variant]["selection_disagreement"]
        low = disagree["min_mean_val_loss"]
        if val is not None and isinstance(low, dict):
            ax.plot(low["epoch"], low["value"], marker="v", ms=6,
                    mfc="#d62728", mec="black", mew=0.4, ls="none", zorder=5,
                    label=f"min val ({VAL_LOSS_COL}) @ ep {low['epoch']}")

        # Fix the scale on the curves the panel is about, then only add a
        # discovered component if it fits. A component that would rescale the
        # axes is listed in the sidecar instead of flattening the main curves.
        # autoscale_view without relim, so the bands (a PolyCollection, which
        # relim would discard) still count towards the limits.
        ax.autoscale_view()
        ylo, yhi = ax.get_ylim()
        skipped = []
        for i, col in enumerate(component_columns(runs)):
            agg = across_folds(runs, col)
            if agg is None:
                continue
            lo, hi = float(np.nanmin(agg["mean"])), float(np.nanmax(agg["mean"]))
            if lo < ylo or hi > yhi:
                skipped.append({"column": col, "mean_min": round(lo, 4),
                                "mean_max": round(hi, 4)})
                continue
            ax.plot(agg[EPOCH_COL], agg["mean"], lw=0.9, ls=":",
                    color=plt.get_cmap("tab10")(2 + i % 7), label=col, zorder=2)
        if skipped:
            omitted[variant] = skipped
        ax.set_ylim(ylo, yhi)

        draw_budget(ax, runs)
        ax.set_title(f"{variant}  ({len(runs)} fold(s))", fontsize=9)
        ax.set_xlabel("epoch (0-based, as logged)", fontsize=8)
        ax.set_ylabel("loss", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        gap = disagree["gap_epochs"]
        if gap is not None:
            note = (f"{note}\nbest {SELECT_COL} is {gap:+d} epoch(s) from the "
                    f"{VAL_LOSS_COL} minimum")
        # Wrapped to the panel and boxed: this note is the caveat that stops a
        # reader comparing an evidential train curve against val_nll, so it has
        # to stay legible where it lands on top of the curves.
        ax.text(0.02, 0.02,
                _wrap_to(note, ax.get_position().width * fig.get_figwidth(), 6),
                transform=ax.transAxes, fontsize=6, color="#444", va="bottom",
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.0), zorder=6)
        ax.legend(fontsize=6, ncol=1, loc="upper right", framealpha=0.85)

    save_panels(
        fig, panel_h,
        "(a)  Train objective vs validation loss per epoch, mean across folds, "
        "band = +/-1 sd\n"
        f"validation curve is {VAL_LOSS_COL} (no val_loss is logged).  Red dashed "
        "line = the shared epoch budget; grey span = epochs where folds have "
        "already stopped (means there are over fewer folds).",
        out_path, dpi)
    return omitted


# --------------------------------------------------------------------------
# figure (b) - validation macro-F1 with the selected epoch marked
# --------------------------------------------------------------------------

def figure_val_f1(per_variant, out_path, dpi):
    names = list(per_variant)
    fig, axes, panel_h = panel_grid(len(names))

    for ax, variant in zip(axes, names):
        runs = per_variant[variant]["runs"]
        agg = across_folds(runs, SELECT_COL)
        shade_partial(ax, agg)

        # Per-fold lines as well as the mean: the mean alone hides that one fold
        # peaked at epoch 1 and another at 57, which is the vit_small/deit_small
        # instability PLAN.md 3.9 says belongs in the discussion.
        for r in runs:
            h = r["history"]
            if SELECT_COL not in h.columns:
                continue
            ax.plot(h[EPOCH_COL], h[SELECT_COL], lw=0.7, alpha=0.55,
                    color="#7f7f7f", zorder=2)
            if r["best_epoch"] is None:
                continue
            row = h.loc[h[EPOCH_COL] == r["best_epoch"]]
            if row.empty or not np.isfinite(row[SELECT_COL].iloc[0]):
                continue
            ax.plot(r["best_epoch"], row[SELECT_COL].iloc[0], marker="*",
                    ms=9, mfc="#2ca02c", mec="black", mew=0.4, zorder=4,
                    ls="none")
        if agg is not None:
            band(ax, agg, "#1f77b4", f"mean {SELECT_COL}")

        draw_budget(ax, runs, patience_window=True)
        bests = [r["best_epoch"] for r in runs if r["best_epoch"] is not None]
        peak = [r["best_val_macro_f1"] for r in runs
                if r["best_val_macro_f1"] is not None]
        ax.set_title(f"{variant}  ({len(runs)} fold(s))", fontsize=9)
        ax.set_xlabel("epoch (0-based, as logged)", fontsize=8)
        ax.set_ylabel(SELECT_COL, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        if bests:
            ax.text(0.02, 0.03,
                    f"selected epoch: mean {np.mean(bests):.1f}, "
                    f"range {min(bests)}-{max(bests)}\n"
                    f"best val {SELECT_COL}: mean {np.mean(peak):.4f}",
                    transform=ax.transAxes, fontsize=6.5, va="bottom",
                    color="#222")
        # No legend: every element is named in the suptitle, and a one-entry
        # legend in the lower right sits exactly where the fold-dropout marker
        # lands on the runs that stop early.

    save_panels(
        fig, panel_h,
        f"(b)  Validation {SELECT_COL} per epoch.  Grey = individual folds, blue "
        "= mean +/-1 sd, star = the epoch whose weights are in checkpoint.pt\n"
        "Red dashed line = the shared epoch budget, pink span = the last patience "
        "window before it.  A star inside that span means the cap stopped that "
        "run, not convergence.",
        out_path, dpi)


# --------------------------------------------------------------------------
# figure (c) - small multiples on identical axes
# --------------------------------------------------------------------------

def figure_small_multiples(per_variant, out_path, dpi, column=None):
    """
    One small panel per variant, shared axes, every other variant behind it in
    grey.

    Shared axes are the whole point: unequal y-limits across panels make a
    flat curve look steep. The grey context traces let a reader compare a panel
    to the rest of the grid without holding numbers in their head.
    """
    column = column or SELECT_COL
    names = list(per_variant)
    aggs = {v: across_folds(per_variant[v]["runs"], column) for v in names}
    aggs = {v: a for v, a in aggs.items() if a is not None}
    if not aggs:
        return []
    names = [v for v in names if v in aggs]

    fig, axes, panel_h = panel_grid(len(names), per_w=2.9, per_h=2.6,
                                ncols=min(4, len(names)),
                                sharex=True, sharey=True)
    for ax, variant in zip(axes, names):
        for other in names:
            if other != variant:
                ax.plot(aggs[other][EPOCH_COL], aggs[other]["mean"],
                        color="0.82", lw=0.7, zorder=1)
        runs = per_variant[variant]["runs"]
        band(ax, aggs[variant], "#1f77b4", None)
        for cap in {r["budget"] - 1 for r in runs}:
            ax.axvline(cap, color="#c0392b", lw=0.9, ls="--", zorder=1)
        hit = sum(r["hit_cap"] for r in runs)
        climb = sum(r["still_improving_at_stop"] for r in runs)
        ax.set_title(f"{variant}\n{len(runs)} fold(s), cap hit {hit}, "
                     f"climbing {climb}", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.25, lw=0.4)
    for ax in axes[:len(names)]:
        ax.set_xlabel("epoch", fontsize=7)
        ax.set_ylabel(column, fontsize=7)
        ax.label_outer()
    drawn = list(names)

    save_panels(
        fig, panel_h,
        f"(c)  Small multiples: mean {column} per epoch, identical axes.  Grey = "
        "the other variants for context, red dashed = the epoch budget.\n"
        "\"climbing\" counts folds that reached the cap with their best epoch "
        "inside the last patience window - those runs were still improving when "
        "the budget ended them.",
        out_path, dpi)
    return drawn


# --------------------------------------------------------------------------
# sidecar artifacts
# --------------------------------------------------------------------------

def epoch_support_table(per_variant):
    """
    Every plotted point, with the number of folds behind it.

    This is the anti-padding receipt: a reviewer can check that the mean at
    epoch 55 came from three folds and not from five, without trusting the shaded
    span in the figure.
    """
    rows = []
    for variant, info in per_variant.items():
        runs = info["runs"]
        cols = [c for c in (TRAIN_LOSS_COL, COMPARABLE_TRAIN_COL, VAL_LOSS_COL,
                            SELECT_COL) if any(c in r["history"].columns
                                               for r in runs)]
        aggs = {c: across_folds(runs, c) for c in cols}
        epochs = sorted({int(e) for a in aggs.values() if a is not None
                         for e in a[EPOCH_COL]})
        for e in epochs:
            row = {"variant": variant, "epoch": e}
            for c, a in aggs.items():
                hit = a[a[EPOCH_COL] == e] if a is not None else None
                if hit is None or hit.empty:
                    row[f"{c}_mean"] = row[f"{c}_sd"] = None
                    row[f"{c}_n_folds"] = 0
                else:
                    row[f"{c}_mean"] = round(float(hit["mean"].iloc[0]), 6)
                    sd = float(hit["sd"].iloc[0])
                    row[f"{c}_sd"] = None if not np.isfinite(sd) else round(sd, 6)
                    row[f"{c}_n_folds"] = int(hit["n_folds"].iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


def provenance(per_variant, args, tag, figures, omitted, notes):
    budgets = sorted({r["budget"] for i in per_variant.values() for r in i["runs"]})
    patiences = sorted({r["patience"] for i in per_variant.values()
                        for r in i["runs"]})
    doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "Codes/src/viz/curves.py",
        "source": "Outputs/runs/*/history.csv (+ config.yaml for the budget)",
        "dataset": args.dataset,
        "seed": args.seed,
        "tag": tag,
        "runs_dir": _relative(args.runs_dir),
        "figures": {k: _relative(v) for k, v in figures.items()},
        "epoch_budget": {
            "epochs_seen": budgets,
            "patience_seen": patiences,
            "source": "each run's config.yaml; the defaults below are fallbacks",
            "defaults_if_config_missing": {"epochs": DEFAULT_BUDGET,
                                           "patience": DEFAULT_PATIENCE},
            "uneven_by_design": ("PLAN.md 3.9 - every architecture gets the same "
                                 "budget, so the cap binds unevenly; that is a "
                                 "reportable protocol, not a defect"),
        },
        "decisions": {
            "validation_loss_column": (
                f"{VAL_LOSS_COL}. The trainer logs no val_loss, so panel (a)'s "
                "validation curve is the validation negative log-likelihood."),
            "train_loss_column": (
                f"{TRAIN_LOSS_COL} (the objective actually minimised); "
                f"{COMPARABLE_TRAIN_COL} is drawn dashed when the two differ, "
                f"because only it shares a functional form with {VAL_LOSS_COL}."),
            "best_epoch_rule": (
                f"last row with {BEST_FLAG_COL}=1, i.e. the epoch whose weights "
                f"are in checkpoint.pt; argmax {SELECT_COL} is the fallback and "
                "the rule used is recorded per run below."),
            "band": ("mean +/-1 sd (ddof=1) across the folds present at that "
                     "epoch; no band is drawn where fewer than 2 folds remain."),
            "short_runs": ("never padded. Folds are aligned on the epoch value; "
                           "a fold that stopped early contributes nothing after "
                           "its last epoch. Per-epoch fold counts are in the "
                           "epoch-support CSV."),
            "epoch_support_blank_vs_zero": (
                "in the epoch-support CSV a blank <col>_n_folds means the variant "
                "never logs that column at all; 0 means it logs it but no fold "
                "reached that epoch. Absent and zero are different facts."),
            "selection_disagreement": (
                f"per variant, the epoch of the best mean {VAL_LOSS_COL} and of "
                f"the best mean {SELECT_COL}, on the across-fold mean curves, "
                f"with the fold count behind each. Selection is on {SELECT_COL}, "
                f"so these need not coincide and on this data they do not; the "
                f"{VAL_LOSS_COL} minimum is marked in figure (a) so the gap is "
                "visible rather than asserted."),
            "hit_cap": "epochs_run >= the run's configured epoch budget.",
            "still_improving_at_stop": (
                "hit_cap and (last_epoch - best_epoch) < patience, i.e. patience "
                "never fired. Strict <, so a run whose stall exactly equals "
                "patience is credited to patience rather than to the cap."),
            "excluded_columns": sorted(NOT_A_LOSS - {TRAIN_LOSS_COL}),
            "excluded_columns_reason": (
                "train_acc is an accuracy in [0,1]; it would sit inside a loss "
                "axis without complaint and mean nothing there."),
        },
        "variants": {},
        "notes": notes,
        "components_omitted_for_scale": omitted or {},
    }
    for variant, info in per_variant.items():
        runs = info["runs"]
        kind, note = info["comparability"]
        bests = [r["best_epoch"] for r in runs if r["best_epoch"] is not None]
        doc["variants"][variant] = {
            "n_runs": len(runs),
            "folds": [r["fold"] for r in runs],
            "losses": sorted({r["loss"] for r in runs}),
            "train_vs_val_loss": {"kind": kind, "note": note},
            "selection_disagreement": info["selection_disagreement"],
            "columns_seen": sorted({c for r in runs for c in r["columns"]}),
            "extra_train_components": component_columns(runs),
            "mean_epochs_run": round(float(np.mean([r["epochs_run"] for r in runs])), 2),
            "mean_best_epoch": (round(float(np.mean(bests)), 2) if bests
                                else "not available"),
            "n_hit_cap": int(sum(r["hit_cap"] for r in runs)),
            "n_still_improving_at_stop": int(sum(r["still_improving_at_stop"]
                                                 for r in runs)),
            "runs": [{k: r[k] for k in (
                "run_id", "model", "fold", "loss", "epochs_run", "last_epoch",
                "best_epoch", "best_val_macro_f1", "selection_rule", "budget",
                "patience", "budget_source", "hit_cap", "stalled_epochs",
                "still_improving_at_stop")} for r in runs],
        }
    return doc


def make_tag(variants, all_requested):
    """
    A filename tag, so a three-variant render never overwrites the full figure.

    Two renders of different variant sets are different figures; giving them one
    filename is how a paper ends up with a caption that does not match the image.
    """
    if all_requested:
        return "all"
    joined = "+".join(variants)
    return joined if len(joined) <= 60 else f"{len(variants)}variants"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+",
                    default=["swin_tiny", "dap_air", "swin_tiny"],
                    help="variant names, or 'all' for every variant on disk")
    ap.add_argument("--dataset", default="gastropath")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--figure", default="all",
                    choices=["loss", "valf1", "grid", "all"])
    ap.add_argument("--min-folds", type=int, default=1,
                    help="skip variants with fewer readable folds than this")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--fig-dir", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "figures" / "results")
    ap.add_argument("--table-dir", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "tables")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    all_requested = len(args.variants) == 1 and args.variants[0] == "all"
    wanted = (discover_variants(args.runs_dir, args.dataset, args.seed)
              if all_requested else list(args.variants))
    if not wanted:
        print(f"error: no runs matching *__{args.dataset}__f*__s{args.seed} "
              f"under {args.runs_dir}", file=sys.stderr)
        return 1

    per_variant, notes = {}, []
    print(f"reading history.csv from {args.runs_dir}")
    for variant in wanted:
        runs, why = collect(variant, args.runs_dir, args.dataset, args.seed)
        notes.extend(why)
        if len(runs) < args.min_folds:
            notes.append(f"{variant}: {len(runs)} readable fold(s) < "
                         f"--min-folds {args.min_folds}; excluded")
            print(f"  {variant:<18} excluded ({len(runs)} fold(s))")
            continue
        per_variant[variant] = {
            "runs": runs,
            "comparability": comparability(runs),
            "selection_disagreement": selection_disagreement(runs),
        }

        capped = [f"f{r['fold']}" for r in runs if r["hit_cap"]]
        climbing = [f"f{r['fold']}" for r in runs if r["still_improving_at_stop"]]
        bests = [r["best_epoch"] for r in runs if r["best_epoch"] is not None]
        epochs = [r["epochs_run"] for r in runs]
        best_txt = (f"best {bests} mean {np.mean(bests):.1f}" if bests
                    else f"best epoch not available (no {SELECT_COL} logged)")
        budgets = "/".join(str(b) for b in sorted({r["budget"] for r in runs}))
        print(f"  {variant:<18} {len(runs)} run(s)  epochs {epochs} "
              f"mean {np.mean(epochs):.1f}  {best_txt}")
        print(f"  {'':<18} hit the {budgets}-epoch cap: {capped or 'none'}"
              f"   still improving at stop: {climbing or 'none'}")
        print(f"  {'':<18} train vs val loss: "
              f"{per_variant[variant]['comparability'][0]}")

    if not per_variant:
        print("error: no variant had a readable history.csv", file=sys.stderr)
        for n in notes:
            print(f"  {n}", file=sys.stderr)
        return 1

    tag = make_tag(list(per_variant), all_requested)
    n_runs = {v: len(i["runs"]) for v, i in per_variant.items()}
    figures, contributors, omitted = {}, {}, {}
    if args.figure in ("loss", "all"):
        path = args.fig_dir / f"curves_a_train_val_loss__{tag}.png"
        omitted = figure_loss(per_variant, path, args.dpi)
        figures["a_train_val_loss"] = path
        contributors["a_train_val_loss"] = list(per_variant)
    if args.figure in ("valf1", "all"):
        path = args.fig_dir / f"curves_b_val_macro_f1__{tag}.png"
        figure_val_f1(per_variant, path, args.dpi)
        figures["b_val_macro_f1"] = path
        contributors["b_val_macro_f1"] = list(per_variant)
    if args.figure in ("grid", "all"):
        path = args.fig_dir / f"curves_c_small_multiples__{tag}.png"
        # Panels are per variant, so (c) can legitimately carry fewer variants
        # than (a) and (b) if one logs no selection metric at all.
        drawn = figure_small_multiples(per_variant, path, args.dpi)
        if drawn:
            figures["c_small_multiples"] = path
            contributors["c_small_multiples"] = drawn
        else:
            notes.append(f"small multiples skipped: no {SELECT_COL} logged by "
                         "any selected variant")

    args.table_dir.mkdir(parents=True, exist_ok=True)
    support = args.table_dir / f"training_dynamics_epoch_support__{tag}.csv"
    epoch_support_table(per_variant).to_csv(support, index=False)
    doc = provenance(per_variant, args, tag, figures, omitted, notes)
    doc_path = args.table_dir / f"training_dynamics__{tag}.json"
    doc_path.write_text(json.dumps(doc, indent=2) + "\n")

    capped = [(r["run_id"], r["budget"], r["still_improving_at_stop"])
              for i in per_variant.values() for r in i["runs"] if r["hit_cap"]]
    print(f"\n{sum(n_runs.values())} run(s) over {len(per_variant)} variant(s)")
    for name, path in figures.items():
        vs = contributors[name]
        print(f"wrote {path}\n      {sum(n_runs[v] for v in vs)} run(s) over "
              f"{len(vs)} variant(s): "
              + ", ".join(f"{v} x{n_runs[v]}" for v in vs))
    print(f"wrote {support}")
    print(f"wrote {doc_path}")

    print(f"\nreached the epoch cap: {len(capped)} run(s)"
          + (" - none" if not capped else ""))
    for run_id, budget, climbing in capped:
        print(f"  {run_id:<48} {budget} ep"
              + ("  (still improving - patience never fired)" if climbing else
                 "  (patience fired at the cap)"))
    if omitted:
        print(f"components omitted for scale (recorded in the json): "
              f"{sorted(omitted)}")
    for n in notes:
        print(f"note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
