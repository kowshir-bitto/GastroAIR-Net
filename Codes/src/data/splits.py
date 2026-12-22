"""
Stage S2 - the frozen cross-validation splits.

Two assignments are stored per image, both made at the level of whole
pseudo-groups so a near-duplicate cluster can never straddle a boundary:

    fold      0..4  the fold in which the image is TEST
    val_fold  0..4  the fold in which the image is VAL   (always != fold)

For fold k:  test = fold==k,  val = val_fold==k,  train = everything else.
Because both labels are constant within a pseudo_group, the three sets are
group-disjoint by construction, not by luck - a cluster is wholly in one of
them.  That is the only defence against leakage here: the dataset carries no
patient or video IDs (PLAN.md 3.2), and the measured leakage gap of +2.8 points
on six low-level features alone shows what plain CV would buy a deep network.

The outer assignment is sklearn's StratifiedGroupKFold.  The val assignment is a
SECOND, independent pass rather than a rotation of the first (val for fold k is
deliberately NOT the test set of fold k+1), so validation-based model selection
is not tied to the outer partition's arbitrary group ordering.  It works cell by
cell: within each (class, outer fold) cell the groups are dealt out over the four
allowed val_fold slots, largest group first, always to the slot currently
holding the fewest images of that class.  Each val_fold therefore ends up with
about a fifth of every class, which is what stratification means here, and
val_fold != fold holds by construction.  Net effect: 60/20/20 train/val/test.

These folds are generated once and frozen.  Every model in the paper - baselines,
ablations, proposed - trains and tests on this exact file, otherwise the paired
statistics in T7 are meaningless.  Nothing at training time may call a splitter;
read SPLITS_CSV instead.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from contracts import (CLASS_NAMES, CLASS_TO_IDX, MANIFEST, N_FOLDS,
                       NUM_CLASSES, SPLIT_COLUMNS, SPLIT_SEED, SPLITS_CSV)

REPORT_JSON = SPLITS_CSV.parent / "split_report.json"


# --------------------------------------------------------------------------
# building
# --------------------------------------------------------------------------

def _outer_folds(labels: np.ndarray, groups: np.ndarray,
                 n_folds: int, seed: int) -> np.ndarray:
    """Test-fold id per image. Stratified on class, grouped on pseudo_group."""
    fold = np.full(len(labels), -1, dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(sgkf.split(np.zeros((len(labels), 1)),
                                                 labels, groups)):
        fold[test_idx] = k
    if (fold < 0).any():
        raise RuntimeError("StratifiedGroupKFold left images unassigned")
    return fold


def _group_frame(labels: np.ndarray, groups: np.ndarray,
                 fold: np.ndarray) -> pd.DataFrame:
    """One row per pseudo_group: its class, its outer fold and its size."""
    g = pd.DataFrame({"group": groups, "label": labels, "fold": fold})
    agg = g.groupby("group").agg(n_label=("label", "nunique"),
                                 n_fold=("fold", "nunique"),
                                 label=("label", "first"),
                                 fold=("fold", "first"),
                                 size=("label", "size"))
    bad_label = agg.index[agg["n_label"] > 1].tolist()
    if bad_label:
        raise ValueError(
            f"{len(bad_label)} pseudo_group(s) span more than one class, e.g. "
            f"{bad_label[:5]}. Stratification assumes one class per group; "
            "build_pseudo_groups.py clusters within class, so the manifest is "
            "inconsistent with that.")
    bad_fold = agg.index[agg["n_fold"] > 1].tolist()
    if bad_fold:
        raise RuntimeError(f"group(s) straddle a fold boundary: {bad_fold[:5]}")
    return agg[["label", "fold", "size"]]


def _val_folds(labels: np.ndarray, groups: np.ndarray, fold: np.ndarray,
               n_folds: int, seed: int) -> np.ndarray:
    """
    Second group-aware stratified pass: a val_fold per group, never equal to
    the group's outer fold.

    Largest-group-first is the classic bin-packing order - placing the big
    clusters while every bin is still nearly empty is what keeps the final
    per-class counts even; doing it in arbitrary order lets one 8-image cluster
    skew a slot at the end with nowhere left to compensate.
    """
    gf = _group_frame(labels, groups, fold)
    gid = gf.index.to_numpy()
    g_label = gf["label"].to_numpy()
    g_fold = gf["fold"].to_numpy()
    g_size = gf["size"].to_numpy()

    # Independent stream, still a pure function of SPLIT_SEED so the file is
    # reproducible from the one seed the paper quotes.
    rng = np.random.default_rng([seed, 1])
    order = np.arange(len(gf))
    rng.shuffle(order)
    order = order[np.argsort(-g_size[order], kind="stable")]

    per_class = np.zeros((n_folds, NUM_CLASSES), dtype=np.int64)
    totals = np.zeros(n_folds, dtype=np.int64)
    assigned = np.full(len(gf), -1, dtype=np.int64)
    for p in order:
        c, f, n = int(g_label[p]), int(g_fold[p]), int(g_size[p])
        allowed = [k for k in range(n_folds) if k != f]
        # Least-loaded slot for this class; total size then slot id break ties.
        k = min(allowed, key=lambda s: (per_class[s, c], totals[s], s))
        assigned[p] = k
        per_class[k, c] += n
        totals[k] += n

    val_fold = pd.Series(assigned, index=gid).reindex(groups).to_numpy(np.int64)
    if (val_fold == fold).any():
        raise RuntimeError("val_fold collided with fold")
    return val_fold


def build_splits(manifest_path=MANIFEST, n_folds: int = N_FOLDS,
                 seed: int = SPLIT_SEED) -> pd.DataFrame:
    """Derive the frozen folds from the manifest. Returns SPLIT_COLUMNS."""
    df = pd.read_csv(manifest_path)
    missing = [c for c in ("relpath", "cls", "pseudo_group") if c not in df.columns]
    if missing:
        raise ValueError(f"{manifest_path} lacks column(s) {missing}")
    unknown = [c for c in df["cls"].unique() if c not in CLASS_TO_IDX]
    if unknown:
        raise ValueError(f"manifest has classes outside CLASS_NAMES: {unknown}")
    if (df["pseudo_group"] < 0).any():
        raise ValueError("manifest pseudo_group is unset (-1); run "
                         "build_pseudo_groups.py --threshold first")
    if df["relpath"].duplicated().any():
        raise ValueError("manifest has duplicate relpath rows")

    labels = df["cls"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    groups = df["pseudo_group"].to_numpy(dtype=np.int64)
    fold = _outer_folds(labels, groups, n_folds, seed)
    val_fold = _val_folds(labels, groups, fold, n_folds, seed)

    # Manifest row order is preserved so folds.csv stays row-aligned with
    # manifest.csv and the cached DINOv2 embeddings.
    out = pd.DataFrame({
        "relpath": df["relpath"].astype(str),
        "cls": df["cls"].astype(str),
        "label": labels,
        "pseudo_group": groups,
        "fold": fold,
        "val_fold": val_fold,
    })
    return out[list(SPLIT_COLUMNS)]


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------

def split_masks(df: pd.DataFrame, fold: int):
    """(train, val, test) boolean masks for one fold. The one definition."""
    test = df["fold"].to_numpy() == fold
    val = df["val_fold"].to_numpy() == fold
    train = ~test & ~val
    return train, val, test


def _class_counts(sub: pd.DataFrame) -> list[int]:
    """Counts in CLASS_NAMES order - never value_counts order, never sorted."""
    seen = sub["cls"].value_counts()
    return [int(seen.get(c, 0)) for c in CLASS_NAMES]


def _split_stats(sub: pd.DataFrame, global_props: np.ndarray) -> dict:
    counts = _class_counts(sub)
    n = int(sum(counts))
    props = np.array(counts, dtype=np.float64) / max(n, 1)
    dev = props - global_props
    return {
        "n": n,
        "n_groups": int(sub["pseudo_group"].nunique()),
        "counts": {c: v for c, v in zip(CLASS_NAMES, counts)},
        "props": {c: round(float(p), 6) for c, p in zip(CLASS_NAMES, props)},
        "class_dev_pp": {c: round(float(d) * 100.0, 4)
                         for c, d in zip(CLASS_NAMES, dev)},
        "max_abs_dev_pp": round(float(np.abs(dev).max()) * 100.0, 4),
        "l1_dev_pp": round(float(np.abs(dev).sum()) * 100.0, 4),
    }


def verify_splits(df: pd.DataFrame, n_folds: int = N_FOLDS) -> dict:
    """
    Check every invariant the rest of the project relies on and return the
    report.  Raises AssertionError listing ALL violations - a silent split bug
    would poison every run downstream, so this is deliberately loud.
    """
    problems = []
    if tuple(df.columns) != SPLIT_COLUMNS:
        problems.append(f"columns {tuple(df.columns)} != {SPLIT_COLUMNS}")
    if df["relpath"].duplicated().any():
        problems.append("duplicate relpath rows")
    wrong = df["label"] != df["cls"].map(CLASS_TO_IDX)
    if wrong.any():
        problems.append(f"{int(wrong.sum())} row(s) where label != CLASS_TO_IDX[cls]")
    for col in ("fold", "val_fold"):
        bad = ~df[col].isin(range(n_folds))
        if bad.any():
            problems.append(f"{int(bad.sum())} row(s) with {col} outside 0..{n_folds - 1}")
    same = df["fold"] == df["val_fold"]
    if same.any():
        problems.append(f"{int(same.sum())} row(s) with val_fold == fold "
                        "(image would be val and test at once)")
    for col in ("fold", "val_fold"):
        spread = df.groupby("pseudo_group")[col].nunique()
        split_groups = spread.index[spread > 1].tolist()
        if split_groups:
            problems.append(f"{len(split_groups)} pseudo_group(s) with more than "
                            f"one {col}, e.g. {split_groups[:5]}")
    if sorted(df["fold"].unique()) != list(range(n_folds)):
        problems.append(f"folds present: {sorted(df['fold'].unique())}")

    sizes = df.groupby("pseudo_group").size()
    global_counts = _class_counts(df)
    global_props = np.array(global_counts, dtype=np.float64) / max(len(df), 1)

    report = {
        "n_images": int(len(df)),
        "n_folds": int(n_folds),
        "class_names": list(CLASS_NAMES),
        "groups": {
            "n_groups": int(len(sizes)),
            "n_multi_image_groups": int((sizes > 1).sum()),
            "images_in_multi_image_groups": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()) if len(sizes) else 0,
            "size_histogram": {str(k): int(v) for k, v in
                               sizes.value_counts().sort_index().items()},
        },
        "global_class_counts": {c: v for c, v in zip(CLASS_NAMES, global_counts)},
        "global_class_props": {c: round(float(p), 6)
                               for c, p in zip(CLASS_NAMES, global_props)},
        "folds": {},
    }

    for k in range(n_folds):
        tr, va, te = split_masks(df, k)
        parts = {"train": df[tr], "val": df[va], "test": df[te]}
        entry = {name: _split_stats(sub, global_props) for name, sub in parts.items()}

        if int(tr.sum() + va.sum() + te.sum()) != len(df):
            problems.append(f"fold {k}: train/val/test do not partition the rows")

        # The proof: no pseudo_group may appear in two of the three sets.
        gsets = {name: set(sub["pseudo_group"].tolist()) for name, sub in parts.items()}
        overlaps = {}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared = gsets[a] & gsets[b]
            overlaps[f"{a}_{b}"] = int(len(shared))
            if shared:
                problems.append(f"fold {k}: {len(shared)} pseudo_group(s) shared "
                                f"between {a} and {b}, e.g. {sorted(shared)[:5]}")
        overlaps["groups_sum"] = int(sum(len(s) for s in gsets.values()))
        overlaps["n_groups"] = int(len(sizes))
        overlaps["ok"] = all(v == 0 for kk, v in overlaps.items()
                             if kk in ("train_val", "train_test", "val_test"))
        entry["group_disjoint"] = overlaps

        for name in ("train", "val", "test"):
            empty = [c for c, v in entry[name]["counts"].items() if v == 0]
            if empty:
                problems.append(f"fold {k}: class(es) {empty} absent from {name}")

        report["folds"][str(k)] = entry

    report["checks"] = {
        "row_count_matches_unique_relpath": bool(
            len(df) == df["relpath"].nunique()),
        "val_fold_never_equals_fold": bool(not (df["fold"] == df["val_fold"]).any()),
        "group_constant_fold": bool(
            (df.groupby("pseudo_group")["fold"].nunique() == 1).all()),
        "group_constant_val_fold": bool(
            (df.groupby("pseudo_group")["val_fold"].nunique() == 1).all()),
        "all_splits_group_disjoint": bool(all(
            report["folds"][str(k)]["group_disjoint"]["ok"] for k in range(n_folds))),
        "every_class_in_every_split": bool(all(
            report["folds"][str(k)][name]["counts"][c] > 0
            for k in range(n_folds) for name in ("train", "val", "test")
            for c in CLASS_NAMES)),
        "n_problems": len(problems),
    }

    if problems:
        raise AssertionError("SPLIT VERIFICATION FAILED:\n  - "
                             + "\n  - ".join(problems))
    return report


def print_report(report: dict) -> None:
    """Human-readable version of verify_splits' output."""
    g = report["groups"]
    print(f"{report['n_images']} images, {g['n_groups']} pseudo-groups, "
          f"{g['n_multi_image_groups']} multi-image groups holding "
          f"{g['images_in_multi_image_groups']} images, largest {g['largest_group']}")
    glob = report["global_class_counts"]
    print("global class counts: "
          + "  ".join(f"{c}={glob[c]}" for c in report["class_names"]))

    names = report["class_names"]
    head = (f"\n  {'split':<6}{'n':>6}{'groups':>8}"
            + "".join(f"{c:>14}" for c in names)
            + f"{'maxdev':>9}{'L1dev':>8}")
    for k in sorted(report["folds"], key=int):
        f = report["folds"][k]
        print(f"\nfold {k}   train={f['train']['n']}  val={f['val']['n']}  "
              f"test={f['test']['n']}")
        print(head.strip("\n"))
        for name in ("train", "val", "test"):
            s = f[name]
            cells = "".join(f"{s['counts'][c]:>14}" for c in names)
            print(f"  {name:<6}{s['n']:>6}{s['n_groups']:>8}{cells}"
                  f"{s['max_abs_dev_pp']:>8.2f}pp{s['l1_dev_pp']:>7.2f}pp")
        d = f["group_disjoint"]
        print(f"  group overlap  train/val={d['train_val']}  "
              f"train/test={d['train_test']}  val/test={d['val_test']}"
              f"   groups used {d['groups_sum']}/{d['n_groups']}"
              f"   -> {'DISJOINT' if d['ok'] else 'LEAKING'}")

    print("\nchecks:")
    for name, ok in report["checks"].items():
        if name == "n_problems":
            continue
        print(f"  [{'ok' if ok else 'FAIL'}] {name}")


# --------------------------------------------------------------------------
# writing / loading
# --------------------------------------------------------------------------

def write_splits(df: pd.DataFrame, path=SPLITS_CSV, force: bool = False) -> None:
    """
    Write folds.csv, refusing to clobber an existing one unless forced.

    Overwriting silently would invalidate every run already in Outputs/runs
    without leaving a trace, which is exactly the failure the run-artifact
    contract exists to prevent.
    """
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_folds(path=SPLITS_CSV) -> pd.DataFrame:
    """Load folds.csv as-is, with the columns typed as the contract states."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run Codes/scripts/build_splits.py first")
    df = pd.read_csv(path)
    if tuple(df.columns) != SPLIT_COLUMNS:
        raise ValueError(f"{path} columns {tuple(df.columns)} != {SPLIT_COLUMNS}")
    for col in ("label", "pseudo_group", "fold", "val_fold"):
        df[col] = df[col].astype(np.int64)
    return df


def load_splits(fold: int, path=SPLITS_CSV):
    """
    (train_df, val_df, test_df) for one fold - what dataset.py calls.

    Row order inside each frame follows folds.csv, and the index is reset so
    position doubles as the run's sample index; that is what makes probs.npy
    row i joinable to sample_ids.csv row i.
    """
    if not 0 <= int(fold) < N_FOLDS:
        raise ValueError(f"fold must be in 0..{N_FOLDS - 1}, got {fold}")
    df = read_folds(path)
    tr, va, te = split_masks(df, int(fold))
    return (df[tr].reset_index(drop=True),
            df[va].reset_index(drop=True),
            df[te].reset_index(drop=True))


__all__ = ["REPORT_JSON", "build_splits", "verify_splits", "print_report",
           "write_splits", "read_folds", "load_splits", "split_masks"]
