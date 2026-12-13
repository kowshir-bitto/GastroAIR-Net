"""
T12 - statistics for the ZERO-SHOT external-dataset results.

WHY THIS IS NOT significance.py WITH A DIFFERENT --dataset. On GastroPath there
are five frozen folds, every model is evaluated on all five, and the scores pair
up fold by fold - so the paired t-test / Wilcoxon / Friedman machinery in
significance.py is the right tool. An external set evaluated zero-shot has ONE
test set. There is nothing to pair over, and a paired t-test across the five
GastroPath fold-checkpoints would be testing "do these five checkpoints differ
from those five checkpoints", not "do the two models differ on this external
data". The tools that do apply here all resample or pair over TEST SAMPLES:

    bootstrap CI      the sampling uncertainty of one model's score on this test
                      set, reported as an interval rather than a bare point
    McNemar           the paired test for two classifiers on the SAME samples;
                      it looks only at the images where they disagree, which is
                      what "one model is better here" actually means
    DeLong            the paired test for two correlated ROC AUCs on the same
                      samples (already implemented in analysis.metrics)
    paired bootstrap  a CI on the DIFFERENCE in a metric, using common random
                      numbers so the pairing is preserved

FIVE CHECKPOINTS ARE NOT FIVE FOLDS. If the five GastroPath fold-checkpoints are
each run over the same external images, the five resulting scores are five models
on one test set. Their spread is model-to-model variability under a fixed test
set; it is NOT a confidence interval on external performance, and quoting
mean +/- sd as if it were would understate the sampling uncertainty by an unknown
amount. Both quantities are written out, in separate rows, each labelled.

THE ACQUISITION-CONFOUND FLOOR TRAVELS TOO. GastroPath has a measured floor: a
Random Forest on six low-level quality descriptors alone reaches 0.5137 grouped
accuracy (PLAN.md 3.7). That number only bounds what is learnable from
acquisition statistics ON GASTROPATH. This script recomputes the same probe on
each external set so the limitation can be worded correctly: a comparable
external floor means the confound is a property of GI endoscopy imaging, while a
much lower external floor means it is specific to how GastroPath was collected.

    python Codes/src/analysis/external_stats.py --self-test
    python Codes/src/analysis/external_stats.py --datasets gastrovision
    python Codes/src/analysis/external_stats.py --n-boot 2000

Outputs:
    Outputs/tables/T12_external_stats.csv        long form, one row per estimate
    Outputs/tables/T12_external_stats.json       every decision, every caveat
    Outputs/tables/T12_external_mapping_<ds>.csv the label mapping, audited
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC))
from analysis.metrics import compute_all, delong_auc_test  # noqa: E402
from analysis.significance import holm, load_probs  # noqa: E402
from contracts import (CLASS_NAMES, COST_MATRIX, NUM_CLASSES,  # noqa: E402
                       N_FOLDS, PROJECT_ROOT, RUNS_DIR)

DATASETS = ("gastrovision",)

# Long form, one estimate per row.  The header never changes, so a run that finds
# no external results still writes a file the table builder can read.
T12_COLUMNS = (
    "dataset", "analysis", "metric", "model_a", "model_b",
    "n_samples", "n_models", "estimate", "ci_low", "ci_high", "ci_level",
    "ci_method", "n_boot", "statistic", "p_value", "correction_family",
    "p_adjusted", "note",
)

# Metrics that get a bootstrap interval.  macro_f1_present is derived below and
# is the one to quote on an external set; see present_class_macro_f1.
CI_METRICS = ("macro_f1_present", "macro_f1", "accuracy", "balanced_accuracy",
              "auc_macro_ovr", "ece", "brier", "expected_cost")

SPREAD_NOTE = (
    "model-to-model variability of the {n} GastroPath fold-checkpoints on ONE "
    "external test set. This is NOT a confidence interval on external "
    "performance: the five scores share every test image, so their spread "
    "measures how much the training fold changed the model, not how much the "
    "score would move on another sample of external images. The bootstrap rows "
    "are the sampling uncertainty."
)

BOOT_NOTE = (
    "percentile bootstrap over the {n} external test samples for one fixed set "
    "of weights; captures sampling uncertainty of this test set only, not "
    "variability across training folds"
)

MACRO_F1_NOTE = (
    "macro-F1 averaged over the {k} classes actually present in this external "
    "test set. The plain macro_f1 row averages over all 5 GastroPath classes and "
    "scores an absent class as 0, which is a mapping artefact rather than a "
    "model failure - quote macro_f1_present externally and say over how many "
    "classes."
)

# RandomForest settings copied from Codes/preprocess/confound_probe.py.  They are
# restated rather than imported because score() there returns fold accuracies and
# this module needs per-sample probabilities; the values must stay in step or the
# external floor stops being comparable to the 0.5137 main-dataset floor.
PROBE_TREES = 400
PROBE_FOLDS = 5


def na(reason: str) -> str:
    """The one spelling of a number that could not be computed."""
    return f"not available: {reason}"


def rel_to_root(path) -> str:
    """Paths in artifacts stay relative to PROJECT_ROOT so the tree is movable."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def row(**kw) -> dict:
    """One T12 row with every column present, blank where it does not apply."""
    out = {c: kw.pop(c, "") for c in T12_COLUMNS}
    if kw:
        raise KeyError(f"unknown T12 column(s): {sorted(kw)}")
    return out


# --------------------------------------------------------------------------
# finding external runs
# --------------------------------------------------------------------------

def parse_run_id(name: str, dataset: str):
    """
    Split "{model}[__{variant}]__{dataset}__f{fold}__s{seed}".

    The variant segment is optional in contracts.RunConfig.run_id, so a run named
    only after its model reports variant == model. Splitting on the dataset token
    rather than counting "__" separators keeps a model or variant name that
    itself contains "__" from shifting every later field.
    """
    marker = f"__{dataset}__f"
    if marker not in name:
        return None
    left, right = name.split(marker, 1)
    fold_s, sep, seed_s = right.partition("__s")
    if not sep or not fold_s.isdigit() or not seed_s.isdigit():
        return None
    model, _, variant = left.partition("__")
    return {"model": model, "variant": variant or model, "fold": int(fold_s),
            "seed": int(seed_s), "run_id": name}


def load_run_arrays(run_dir: Path):
    """
    probs/labels/relpaths for one run, or (None, reason).

    Read defensively for the reason given in significance.load_probs: a
    metrics.json is not proof the per-sample arrays survived, and a 0-byte
    probs.npy behind an apparently complete run must be skipped loudly here
    rather than crash three tables later.
    """
    try:
        probs = np.load(run_dir / "probs.npy")
        labels = np.load(run_dir / "labels.npy")
    except Exception as exc:                                       # noqa: BLE001
        return None, f"{type(exc).__name__} reading probs/labels: {exc}"
    if probs.ndim != 2 or probs.shape[1] != NUM_CLASSES:
        return None, f"probs shape {probs.shape}, expected (N, {NUM_CLASSES})"
    if len(probs) != len(labels) or len(probs) == 0:
        return None, f"probs {probs.shape} / labels {labels.shape} disagree"
    relpaths = None
    ids = run_dir / "sample_ids.csv"
    if ids.exists():
        try:
            relpaths = pd.read_csv(ids)["relpath"].astype(str).tolist()
        except Exception:                                          # noqa: BLE001
            relpaths = None
        if relpaths is not None and len(relpaths) != len(probs):
            relpaths = None
    return {"probs": np.asarray(probs, dtype=np.float64),
            "labels": np.asarray(labels).astype(np.int64),
            "relpaths": relpaths}, ""


def find_external_runs(dataset: str, search_dirs) -> tuple[list, list]:
    """Every readable run whose run_id names this dataset, plus skip reasons."""
    found, skipped, seen = [], [], set()
    for base in search_dirs:
        base = Path(base)
        if not base.is_dir():
            continue
        for d in sorted(base.glob(f"**/*__{dataset}__f*__s*")):
            if not d.is_dir() or d in seen:
                continue
            seen.add(d)
            meta = parse_run_id(d.name, dataset)
            if meta is None:
                continue
            arrays, why = load_run_arrays(d)
            if arrays is None:
                skipped.append({"run_dir": rel_to_root(d),
                                "reason": why})
                continue
            found.append({**meta, **arrays, "run_dir": d})
    return found, skipped


def align_runs(runs):
    """
    Force every run onto one row order, or drop the ones that cannot be aligned.

    McNemar, DeLong and the paired bootstrap all assume row i of model A and row
    i of model B are the same image. Two evaluation scripts can easily enumerate
    a directory in different orders, so relpaths are used to reorder when they
    are available and identical as a set. When they are not, the fallback test is
    that the label vectors match exactly - weaker, but it still catches a
    different subsample or a different class mapping.
    """
    ref = runs[0]
    kept, dropped = [ref], []
    for r in runs[1:]:
        if len(r["labels"]) != len(ref["labels"]):
            dropped.append((r, f"{len(r['labels'])} rows vs {len(ref['labels'])} "
                               f"in {ref['run_id']}"))
            continue
        if ref["relpaths"] and r["relpaths"]:
            if set(r["relpaths"]) != set(ref["relpaths"]):
                dropped.append((r, "sample_ids.csv lists different images"))
                continue
            if r["relpaths"] != ref["relpaths"]:
                pos = {p: i for i, p in enumerate(r["relpaths"])}
                order = np.array([pos[p] for p in ref["relpaths"]])
                r = {**r, "probs": r["probs"][order],
                     "labels": r["labels"][order],
                     "relpaths": list(ref["relpaths"]), "reordered": True}
        if not np.array_equal(r["labels"], ref["labels"]):
            dropped.append((r, "labels differ from the reference run even after "
                               "alignment - different subset or class mapping"))
            continue
        kept.append(r)
    return kept, dropped


# --------------------------------------------------------------------------
# metrics on one prediction set
# --------------------------------------------------------------------------

def present_class_macro_f1(m: dict, n_present: int) -> float:
    """
    Macro-F1 over the classes that exist in this test set.

    Re-aggregated from compute_all's per-class f1_<k>, never recomputed: an
    external set that maps to 4 of the 5 classes has support 0 for the fifth, and
    precision_recall_fscore_support scores an absent class as F1=0, so the
    5-class macro average is depressed by a mapping artefact. Averaging the
    classes that are actually there is the honest number, and the row says how
    many classes it covers.
    """
    vals = [m[f"f1_{k}"] for k in range(NUM_CLASSES) if m[f"support_{k}"] > 0]
    return float(np.mean(vals)) if vals and n_present else float("nan")


def all_metrics(probs, labels) -> dict:
    """compute_all plus the present-class macro-F1 derived from its own output."""
    m = compute_all(probs, labels, cost_matrix=COST_MATRIX)
    n_present = int(len(np.unique(labels)))
    m["macro_f1_present"] = present_class_macro_f1(m, n_present)
    m["n_classes_present"] = n_present
    return m


def boot_indices(n, n_boot, rng):
    """
    One index matrix reused by every model on this dataset (common random
    numbers), so a difference between two models is not confounded with a
    difference between two sets of resamples and the paired delta below is exact.
    """
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int64).astype(np.int32)


def bootstrap_metrics(probs, labels, idx, keys=CI_METRICS):
    """
    Percentile bootstrap of `keys` over test samples.

    Also counts resamples that lost a class entirely; macro averages are unstable
    in those draws, so the count is reported rather than silently absorbed.
    """
    n_present = int(len(np.unique(labels)))
    draws = {k: np.empty(len(idx)) for k in keys}
    degenerate = 0
    for b, i in enumerate(idx):
        lb = labels[i]
        if len(np.unique(lb)) < n_present:
            degenerate += 1
        m = all_metrics(probs[i], lb)
        for k in keys:
            draws[k][b] = m.get(k, np.nan)
    return draws, degenerate


def percentile_ci(draws, level):
    lo = (1.0 - level) / 2.0 * 100.0
    ok = draws[np.isfinite(draws)]
    if ok.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(ok, lo)), float(np.percentile(ok, 100.0 - lo))


# --------------------------------------------------------------------------
# the paired tests
# --------------------------------------------------------------------------

def mcnemar(correct_a, correct_b, exact_max=25) -> dict:
    """
    McNemar's test for two classifiers on the SAME test samples.

    Only the discordant pairs carry information: images both models get right, or
    both get wrong, say nothing about which is better. n01 counts "A right, B
    wrong" and n10 the reverse, and the null is n01 == n10.

    Below `exact_max` discordant pairs the exact binomial test is used, because
    the chi-square approximation is unreliable when b+c is small - and on an
    external set where two variants agree on almost everything, b+c small is the
    normal case rather than the exception. Above it, chi-square with Edwards'
    continuity correction, which is what "McNemar's test" means in most papers.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    nd = n01 + n10
    if nd == 0:
        return {"n01": 0, "n10": 0, "n_discordant": 0, "statistic": 0.0,
                "p": 1.0, "method": "no discordant pairs: the two models are "
                                    "right and wrong on exactly the same images"}
    if nd <= exact_max:
        return {"n01": n01, "n10": n10, "n_discordant": nd,
                "statistic": float(min(n01, n10)),
                "p": float(stats.binomtest(n01, nd, 0.5).pvalue),
                "method": f"exact binomial on {nd} discordant pairs "
                          f"(<= {exact_max}, chi-square unreliable)"}
    chi2 = (abs(n01 - n10) - 1.0) ** 2 / nd
    return {"n01": n01, "n10": n10, "n_discordant": nd, "statistic": float(chi2),
            "p": float(stats.chi2.sf(chi2, 1)),
            "method": f"chi-square with continuity correction on {nd} "
                      f"discordant pairs"}


def paired_bootstrap_delta(probs_a, probs_b, labels, idx, metric, level):
    """
    CI on metric(A) - metric(B) using the same resample for both models.

    This answers the question McNemar cannot: McNemar tests whether the pattern
    of correct/incorrect differs, but a macro-F1 gap is about which classes those
    errors fall in. Common random numbers keep the pairing, so the CI is on the
    difference rather than on two independently noisy numbers.

    The two-sided bootstrap p is the usual proportion-based one and cannot go
    below 2/n_boot; with 200 draws the floor is 0.01, so a small p here means
    "at the resolution of this bootstrap", which the note records.
    """
    da, _ = bootstrap_metrics(probs_a, labels, idx, keys=(metric,))
    db, _ = bootstrap_metrics(probs_b, labels, idx, keys=(metric,))
    d = da[metric] - db[metric]
    ok = d[np.isfinite(d)]
    point = all_metrics(probs_a, labels)[metric] - all_metrics(probs_b, labels)[metric]
    lo, hi = percentile_ci(d, level)
    if ok.size == 0:
        return {"delta": point, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    p = 2.0 * min((ok <= 0).mean(), (ok >= 0).mean())
    return {"delta": float(point), "ci_low": lo, "ci_high": hi,
            "p": float(min(1.0, max(p, 1.0 / len(ok))))}


# --------------------------------------------------------------------------
# the external acquisition-confound probe
# --------------------------------------------------------------------------

def quality_metrics_fn():
    """The one definition of the six descriptors, imported by path."""
    preprocess = str(PROJECT_ROOT / "Codes" / "preprocess")
    if preprocess not in sys.path:
        sys.path.insert(0, preprocess)
    from confound_probe import FEATURES, quality_metrics  # noqa: E402
    return FEATURES, quality_metrics


def probe_features(dataset, root, mapping, cache_path, max_per_class, seed,
                   log=print):
    """
    Six low-level quality descriptors per mapped external image, and where they
    came from.

    First choice is data.external.read_manifest(dataset): that manifest is the
    authoritative external table, its descriptor columns were produced by
    preprocess/confound_probe.quality_metrics - the same function that produced
    the 0.5137 GastroPath floor - and it carries dup_group, which lets the probe
    be scored group-aware as well as plain. If the manifest has not been built
    yet the descriptors are computed here from the same function and cached, so
    the floor is still reportable. The two sources are not interchangeable (a
    manifest built with --limit-per-class is a different measurement from a full
    scan), hence the provenance string travels with the frame.
    """
    FEATURES, quality_metrics = quality_metrics_fn()
    keep = ["relpath", "external_class", "cls", "label"] + list(FEATURES)

    try:
        import data.external as ext
        man = ext.read_manifest(dataset)
        df = man[[c for c in keep + ["dup_group"] if c in man.columns]].copy()
        source = f"data.external.read_manifest({dataset!r})"
        log(f"    descriptors: {len(df)} rows from {source}")
    except Exception as exc:                                       # noqa: BLE001
        log(f"    external manifest unavailable ({type(exc).__name__}: {exc}); "
            f"computing descriptors from the images instead")
        df, source = scan_descriptors(dataset, root, mapping, cache_path,
                                      FEATURES, quality_metrics, log)
        if df is None:
            return None, FEATURES, source, na("no descriptors could be computed")

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return None, FEATURES, source, na(f"descriptor column(s) {missing} "
                                          f"absent from {source}")
    if 0 < max_per_class < len(df):
        # Subsample per EXTERNAL folder, at random rather than by taking a
        # prefix: endoscopy filenames often follow acquisition order, so a
        # prefix would sample one session per class.
        rng = np.random.default_rng(seed)
        keep = []
        for _, g in df.groupby("external_class", sort=True):
            idx = g.index.to_numpy()
            if len(idx) > max_per_class:
                idx = rng.choice(idx, max_per_class, replace=False)
            keep.append(idx)
        df = df.loc[np.sort(np.concatenate(keep))].reset_index(drop=True)
        source += (f" [subsampled to <= {max_per_class} images per external "
                   f"folder, seed {seed} - a smoke-test setting that also moves "
                   f"the majority baseline]")
    return df, FEATURES, source, ""


def scan_descriptors(dataset, root, mapping, cache_path, features,
                     quality_metrics, log=print):
    """
    Fallback for when the external manifest has not been built: read the mapped
    folders directly and cache the descriptors, which depend only on the pixels.
    """
    from PIL import Image

    wanted = []
    for folder in sorted(mapping):                 # sorted folders, but the LABEL
        d = root / folder                          # comes from CLASS_NAMES order
        if not d.is_dir():
            continue
        for p in sorted(q for q in d.iterdir()
                        if q.suffix.lower() in (".jpg", ".jpeg", ".png")):
            wanted.append({"relpath": f"{folder}/{p.name}",
                           "external_class": folder, "cls": mapping[folder],
                           "label": CLASS_NAMES.index(mapping[folder])})
    if not wanted:
        return None, na("no mapped folders with images on disk")

    df = pd.DataFrame(wanted)
    cached = pd.DataFrame()
    if cache_path.exists():
        try:
            cached = pd.read_csv(cache_path)
        except Exception:                                          # noqa: BLE001
            cached = pd.DataFrame()
    have = set(cached["relpath"]) if "relpath" in cached.columns else set()
    todo = [r for r in df.relpath if r not in have]
    log(f"    descriptors: {len(df) - len(todo)} cached, {len(todo)} to compute")

    rows = []
    for i, rel in enumerate(todo, 1):
        try:
            with Image.open(root / rel) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:                                   # noqa: BLE001
            log(f"    [skip] {rel}: {type(exc).__name__}: {exc}")
            continue
        rows.append({"relpath": rel, **quality_metrics(arr)})
        if i % 500 == 0 or i == len(todo):
            log(f"      {i}/{len(todo)}")
    if rows:
        cached = pd.concat([cached, pd.DataFrame(rows)], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached.drop_duplicates("relpath", keep="last").to_csv(cache_path,
                                                              index=False)
    out = df.merge(cached, on="relpath", how="inner")
    if out.empty:
        return None, na("no descriptors could be computed")
    return out, (f"computed here from the images under {root.name} and cached "
                 f"in {cache_path.name}; the external manifest was not "
                 f"available")


def run_probe(feat, features, source, seed, idx_rng, n_boot, level, log=print):
    """
    The RF probe on descriptors only, scored three ways.

    Pooled out-of-fold predictions go through compute_all, so the probe's
    accuracy is produced by the same code as every other accuracy in the paper
    and it comes with per-sample probabilities the bootstrap can resample. The
    fold-averaged accuracy is reported alongside because that is exactly how the
    0.5137 / 0.5418 GastroPath numbers were produced, and the two differ slightly
    whenever the folds are not the same size.

    The group-aware score uses dup_group, which is EXACT pixel duplication. That
    is much weaker than GastroPath's pseudo_group (DINOv2 + complete linkage),
    which also catches near-duplicate frames from one video. So the external
    grouped number still contains near-duplicate leakage, and the GastroPath
    figure it is comparable to is the PLAIN 0.5418, not the grouped 0.5137.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                         cross_val_predict, cross_val_score)

    X = feat[features].to_numpy(dtype=np.float64)
    y = feat["label"].to_numpy(dtype=np.int64)
    classes = sorted(set(y.tolist()))
    counts = feat["cls"].value_counts().to_dict()
    if len(classes) < 2:
        return na(f"only one mapped class present ({classes})")
    n_splits = min(PROBE_FOLDS, int(min(np.bincount(y)[classes])))
    if n_splits < 2:
        return na("the smallest mapped class has fewer than 2 images")

    rf = RandomForestClassifier(n_estimators=PROBE_TREES, random_state=seed,
                                n_jobs=-1)
    cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    fold_acc = cross_val_score(rf, X, y, cv=cv, scoring="accuracy")
    proba = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")

    grouped = na("the descriptor table has no dup_group column")
    if "dup_group" in feat.columns:
        groups = feat["dup_group"].to_numpy(dtype=np.int64)
        n_multi = int((pd.Series(groups).value_counts() > 1).sum())
        if n_multi == 0:
            grouped = na(f"all {len(set(groups.tolist()))} dup_groups are "
                         f"singletons - no exact pixel duplicates exist, so a "
                         f"grouped split is identical to the plain one")
        else:
            g_acc = cross_val_score(
                rf, X, y, groups=groups,
                cv=StratifiedGroupKFold(n_splits, shuffle=True,
                                        random_state=seed),
                scoring="accuracy")
            grouped = {
                "accuracy_fold_mean": float(g_acc.mean()),
                "accuracy_fold_sd": float(g_acc.std()),
                "accuracy_folds": [round(float(v), 4) for v in g_acc],
                "leakage_gap": float(fold_acc.mean() - g_acc.mean()),
                "n_multi_image_dup_groups": n_multi,
                "note": "dup_group is EXACT pixel duplication (sha1 over decoded "
                        "RGB). GastroPath's grouped 0.5137 uses pseudo_group "
                        "(DINOv2 + complete linkage), which also splits "
                        "near-duplicate video frames. This number therefore "
                        "still carries near-duplicate leakage and is NOT the "
                        "counterpart of 0.5137 - the plain rows are.",
            }

    # cross_val_predict returns one column per class PRESENT in y, in ascending
    # order; scatter them back into CLASS_NAMES positions so compute_all sees the
    # project's label space and an absent class stays absent instead of shifting
    # every later column.
    probs = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
    probs[:, np.array(classes)] = proba
    m = all_metrics(probs, y)

    idx = boot_indices(len(y), n_boot, idx_rng)
    draws, degenerate = bootstrap_metrics(probs, y, idx,
                                          keys=("accuracy", "macro_f1_present"))
    majority = float(pd.Series(y).value_counts(normalize=True).max())
    chance = 1.0 / len(classes)
    log(f"    probe: n={len(y)} classes={len(classes)} "
        f"pooled acc={m['accuracy']:.4f} fold-mean={fold_acc.mean():.4f} "
        f"chance={chance:.4f} majority={majority:.4f}")
    return {
        "n_images": int(len(y)),
        "n_classes": len(classes),
        "class_counts": counts,
        "features": list(features),
        "descriptor_source": source,
        "cv": f"plain StratifiedKFold({n_splits}, shuffle, seed={seed})",
        "accuracy_pooled_oof": m["accuracy"],
        "accuracy_pooled_ci": percentile_ci(draws["accuracy"], level),
        "macro_f1_present_pooled_oof": m["macro_f1_present"],
        "macro_f1_present_ci": percentile_ci(draws["macro_f1_present"], level),
        "accuracy_fold_mean": float(fold_acc.mean()),
        "accuracy_fold_sd": float(fold_acc.std()),
        "accuracy_folds": [round(float(v), 4) for v in fold_acc],
        "chance": chance,
        "majority": majority,
        # (acc - majority) / (1 - majority): the share of the headroom above the
        # trivial classifier that acquisition statistics alone recover. Raw
        # accuracies are not comparable between a 5-class and a 4-class probe;
        # this is.
        "lift_over_majority": float((m["accuracy"] - majority) / (1.0 - majority)),
        "n_boot_degenerate": int(degenerate),
        "grouped_cv": grouped,
        "grouped_cv_caveat":
            "No pseudo_group (DINOv2 near-duplicate) clustering exists for these "
            "external datasets, so near-duplicate frames from one video can "
            "straddle the probe's folds however it is scored. The GastroPath "
            "number this is comparable to is the PLAIN 0.5418, not the grouped "
            "0.5137.",
    }


def floor_comparison(probe, floor) -> dict:
    """
    Is the acquisition confound a GastroPath artefact or a property of GI
    endoscopy imaging? This is the sentence the limitation section depends on.

    Compared on LIFT OVER THE MAJORITY BASELINE, never on raw accuracy. The
    probes run over different class counts with very different priors -
    GastroVision's mapped set is 55 % one class against GastroPath's 27 % - so a
    raw external accuracy above the GastroPath one may mean nothing but a larger
    majority class.

    The uncertainty is one-sided: the external lift carries a bootstrap CI while
    the GastroPath figure is treated as a fixed reference, although it has its
    own 5-fold spread. "Inside the interval" therefore means "an external set of
    this size cannot tell the two apart", which is weaker than an equivalence
    test and is worded that way.
    """
    if not isinstance(floor, dict) or "plain_mean" not in floor:
        return {"verdict": na("the GastroPath floor artifact could not be read, "
                              "so there is nothing to compare against")}
    gp = (floor["plain_mean"] - floor["majority"]) / (1.0 - floor["majority"])
    maj = probe["majority"]
    lo, hi = ((v - maj) / (1.0 - maj) for v in probe["accuracy_pooled_ci"])
    ext = probe["lift_over_majority"]
    if lo <= gp <= hi:
        verdict = ("COMPARABLE: the GastroPath lift falls inside the external "
                   "interval, so this external set cannot distinguish the two. "
                   "Word the limitation as a property of GI endoscopy imaging "
                   "rather than of GastroPath's collection.")
    elif gp < lo:
        verdict = ("STRONGER EXTERNALLY: acquisition statistics recover MORE of "
                   "the headroom here than on GastroPath. The confound is "
                   "certainly not a GastroPath artefact; if anything this "
                   "external set is the weaker test of image content.")
    else:
        verdict = ("WEAKER EXTERNALLY: acquisition statistics recover LESS of "
                   "the headroom here than on GastroPath, so part of the "
                   "GastroPath confound is specific to how that set was "
                   "collected. The limitation must say so.")
    return {
        "compared_on": "lift over majority = (accuracy - majority) / "
                       "(1 - majority); raw accuracies are not comparable across "
                       "different class counts and priors",
        "gastropath_plain_lift": float(gp),
        "gastropath_plain_accuracy": floor["plain_mean"],
        "gastropath_majority": floor["majority"],
        "external_lift": float(ext),
        "external_lift_ci": [float(lo), float(hi)],
        "verdict": verdict,
        "uncertainty_note": "the CI is on the external lift only; the GastroPath "
                            "reference is treated as fixed although it has a "
                            "5-fold sd of its own, so this is a descriptive "
                            "comparison and not an equivalence test",
    }


def main_floor(log=print) -> dict:
    """The GastroPath floor, read from its artifact rather than hard-coded."""
    path = PROJECT_ROOT / "Outputs" / "tables" / "confound_probe.json"
    try:
        doc = json.loads(path.read_text())["raw"]
    except Exception as exc:                                       # noqa: BLE001
        log(f"  confound_probe.json unreadable ({type(exc).__name__}); the "
            f"external floor will be reported without its GastroPath reference")
        return {"source": na(f"{path.name} unreadable: {exc}")}
    return {"source": str(path.relative_to(PROJECT_ROOT)),
            "grouped_mean": doc["grouped_mean"], "plain_mean": doc["plain_mean"],
            "chance": 0.2, "majority": 0.266,
            "note": "grouped is the honest GastroPath figure; plain is the one "
                    "the ungrouped external probe below is comparable to"}


# --------------------------------------------------------------------------
# synthetic proof that the tests behave
# --------------------------------------------------------------------------

def self_test(n=600, n_boot=400, level=0.95, seed=0, log=print):
    """
    Synthetic cases with known answers, so a reader can see the machinery is
    wired up rather than take it on trust.

    Each case states what it must produce and whether it did. These are checks on
    this file, not results about any dataset, and they are written to the CSV
    under dataset "synthetic" so they can never be mistaken for one.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, NUM_CLASSES, size=n)
    cases, rows = [], []

    def probs_from(correct):
        """Confident probabilities that are right exactly where `correct` is."""
        p = np.full((n, NUM_CLASSES), 0.02)
        hit = np.where(correct, labels, (labels + 1) % NUM_CLASSES)
        p[np.arange(n), hit] = 0.92
        return p / p.sum(axis=1, keepdims=True)

    ca = rng.random(n) < 0.75
    pa = probs_from(ca)
    pb_mirror = probs_from(~ca)                      # right exactly where A is wrong
    pb_same = probs_from(ca)

    r = mcnemar(ca, ~ca)
    cases.append({"case": "A correct exactly where B is wrong",
                  "expect": "p far below 0.05 - maximal disagreement",
                  "p": r["p"], "detail": f"n01={r['n01']} n10={r['n10']}",
                  "pass": bool(r["p"] < 1e-6)})
    r_same = mcnemar(ca, ca)
    cases.append({"case": "identical predictions",
                  "expect": "p = 1.0, zero discordant pairs",
                  "p": r_same["p"], "detail": r_same["method"],
                  "pass": bool(r_same["p"] == 1.0 and r_same["n_discordant"] == 0)})
    # Symmetric disagreement: the two models differ on 120 images but neither
    # wins any of them more often. Built exactly rather than at random, because
    # the point is that McNemar reads the IMBALANCE of the discordant pairs and
    # not their number - a test that fired here would fire on any two models that
    # simply make different mistakes.
    sym_a, sym_b = np.ones(n, dtype=bool), np.ones(n, dtype=bool)
    sym_a[:60] = False
    sym_b[60:120] = False
    r_sym = mcnemar(sym_a, sym_b)
    cases.append({"case": "symmetric disagreement, neither model wins",
                  "expect": "p well above 0.05 despite 120 discordant pairs",
                  "p": r_sym["p"],
                  "detail": f"n01={r_sym['n01']} n10={r_sym['n10']}",
                  "pass": bool(r_sym["p"] > 0.05 and r_sym["n_discordant"] == 120)})

    # Bootstrap accuracy CI against the closed-form binomial interval. Accuracy is
    # a mean of Bernoulli draws, so the two must agree to within Monte-Carlo
    # noise; if they do not, the resampling is wrong.
    idx = boot_indices(n, n_boot, np.random.default_rng(seed + 1))
    draws, degenerate = bootstrap_metrics(pa, labels, idx, keys=("accuracy",))
    lo, hi = percentile_ci(draws["accuracy"], level)
    acc = all_metrics(pa, labels)["accuracy"]
    half_normal = 1.959963985 * np.sqrt(acc * (1 - acc) / n)
    half_boot = (hi - lo) / 2.0
    cases.append({"case": "bootstrap accuracy CI vs the binomial closed form",
                  "expect": "half-widths agree within 15%",
                  "p": float("nan"),
                  "detail": f"acc={acc:.4f} boot=[{lo:.4f},{hi:.4f}] "
                            f"half_boot={half_boot:.4f} "
                            f"half_normal={half_normal:.4f} "
                            f"degenerate_resamples={degenerate}",
                  "pass": bool(abs(half_boot - half_normal) / half_normal < 0.15)})

    d_same = paired_bootstrap_delta(pa, pb_same, labels, idx, "accuracy", level)
    cases.append({"case": "paired bootstrap delta, identical models",
                  "expect": "delta 0 and a CI of exactly [0, 0]",
                  "p": d_same["p"],
                  "detail": f"delta={d_same['delta']:.6f} "
                            f"CI=[{d_same['ci_low']:.6f},{d_same['ci_high']:.6f}]",
                  "pass": bool(abs(d_same["delta"]) < 1e-12
                               and abs(d_same["ci_low"]) < 1e-12
                               and abs(d_same["ci_high"]) < 1e-12)})
    d_mir = paired_bootstrap_delta(pa, pb_mirror, labels, idx, "accuracy", level)
    cases.append({"case": "paired bootstrap delta, mirrored models",
                  "expect": "delta ~ +0.5 and a CI that excludes 0",
                  "p": d_mir["p"],
                  "detail": f"delta={d_mir['delta']:+.4f} "
                            f"CI=[{d_mir['ci_low']:+.4f},{d_mir['ci_high']:+.4f}]",
                  "pass": bool(d_mir["ci_low"] > 0)})

    dl = delong_auc_test(pa, pb_mirror, labels)
    cases.append({"case": "DeLong, mirrored models",
                  "expect": "the better model's AUC is higher and p is small",
                  "p": dl["p"],
                  "detail": f"auc_a={dl['auc_a']:.4f} auc_b={dl['auc_b']:.4f}",
                  "pass": bool(np.isfinite(dl["p"]) and dl["p"] < 0.05
                               and dl["auc_a"] > dl["auc_b"])})

    log(f"\nself-test ({n} synthetic samples, {n_boot} bootstrap draws)")
    for c in cases:
        log(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['case']}")
        log(f"         expect: {c['expect']}")
        log(f"         got:    {c['detail']}"
            + ("" if not np.isfinite(c["p"]) else f"  p={c['p']:.3g}"))
        rows.append(row(dataset="synthetic", analysis="self_test",
                        metric="accuracy", model_a=c["case"],
                        n_samples=n, n_boot=n_boot,
                        p_value="" if not np.isfinite(c["p"]) else c["p"],
                        note=f"{'PASS' if c['pass'] else 'FAIL'} - expected "
                             f"{c['expect']}; got {c['detail']}"))
    n_fail = sum(1 for c in cases if not c["pass"])
    log(f"  {len(cases) - n_fail}/{len(cases)} passed")
    return rows, {"n_cases": len(cases), "n_failed": n_fail,
                  "cases": [{k: (None if k == "p" and not np.isfinite(v) else v)
                             for k, v in c.items()} for c in cases]}


# --------------------------------------------------------------------------
# per-dataset analysis
# --------------------------------------------------------------------------

def dataset_caveats(dataset, variants):
    """
    The dataset's own notes, plus the ones that only this module can know.

    data.external.DATASET_NOTES is the canonical wording (subset status, missing
    cancer class, the HyperKvasir leakage). It is quoted rather than paraphrased
    so the caveat a reader meets in T6 is the caveat they meet in T12; the
    constants below are only used if that module cannot be reached.
    """
    try:
        import data.external as ext
        out = list(ext.DATASET_NOTES[dataset])
    except Exception:                                              # noqa: BLE001
        out = [LEAKAGE_WARNING]
    # GastroVision is the cleaner external set but not a clean one: one of its
    # two centres is Baerum Hospital, which is also HyperKvasir's source, and
    # HyperKvasir supplies the DAP pretraining checkpoint. No image-level overlap
    # check has been run, so any DAP-carrying variant evaluated here needs that
    # said out loud rather than left for a reader to infer.
    dap = sorted(v for v in variants if "dap" in v)
    if dap:
        out.append(f"Variants carrying DAP pretraining are evaluated here: "
                   f"{dap}. Their pretraining source (HyperKvasir) shares a "
                   f"centre with this dataset, and no image-level overlap check "
                   f"has been run, so 'unseen' means 'not a dataset known to "
                   f"contain the pretraining images', not 'unseen centre'.")
    out.append(
        "Every p-value in this table came from a test over TEST SAMPLES "
        "(McNemar, DeLong, bootstrap), never over folds. There is one external "
        "test set, so fold-level paired tests do not apply here.")
    return out


def analyse_dataset(dataset, args, log=print):
    """Every T12 row for one external dataset, plus the JSON section."""
    rows = []
    section = {"caveats": [], "runs": na("not searched")}

    # data.external owns the T6 label mapping for this project. Depending on it
    # rather than restating the mapping is the only way T12 and T6 cannot end up
    # disagreeing about which GastroVision folder is "Polyp" - which is the first
    # thing a reviewer will check. If it cannot be imported, nothing here invents
    # a substitute mapping; the dataset is reported as unavailable and why.
    try:
        import data.external as ext
        mapping = ext.mapping_for(dataset)
        root = ext.resolve_root(dataset)
    except Exception as exc:                                       # noqa: BLE001
        why = (f"data.external.mapping_for({dataset!r}) failed "
               f"({type(exc).__name__}: {exc}). It owns the external label "
               f"mapping, and nothing here invents its own.")
        log(f"  {na(why)}")
        section["mapping"] = na(why)
        return rows, section

    map_csv = args.out_dir / f"T12_external_mapping_{dataset}.csv"
    try:
        audit = ext.mapping_table([dataset])
        audit.to_csv(map_csv, index=False)
        decisions = f"{len(audit)} row(s) -> {map_csv.name}"
    except Exception as exc:                                       # noqa: BLE001
        decisions = na(f"data.external.mapping_table failed: {exc}")
        map_csv = None
    log(f"  root: {rel_to_root(root)}")
    log(f"  mapping: {len(mapping)} folder(s) mapped; audit {decisions}")
    section.update({
        "root": rel_to_root(root),
        "mapping_source": f"data.external.mapping_for({dataset!r})",
        "mapping": {c: sorted(f for f, t in mapping.items() if t == c)
                    for c in CLASS_NAMES},
        "mapping_audit_csv": map_csv.name if map_csv else decisions,
        "mapping_note": "the mapping and its audit table come from "
                        "data.external, the module that owns T6, so T6 and T12 "
                        "cannot disagree about which folder is which class. "
                        "T6_label_mapping.csv carries the per-folder rationale "
                        "and every exclusion reason.",
        "classes_mappable": sorted(set(mapping.values()), key=CLASS_NAMES.index),
    })

    # ---- the runs -----------------------------------------------------------
    search = args.runs_dir or [RUNS_DIR, PROJECT_ROOT / "Outputs" / "external"]
    runs, skipped = find_external_runs(dataset, search)
    section["searched"] = [rel_to_root(p) for p in search]
    section["skipped_runs"] = skipped
    if not runs:
        why = (f"no readable run directory matching "
               f"*__{dataset}__f<fold>__s<seed> under "
               f"{[rel_to_root(p) for p in search]}. The zero-shot evaluation "
               f"has not been run yet; the confound probe below needs no runs "
               f"and is reported anyway.")
        log(f"  {na(why)}")
        section["runs"] = na(why)
    else:
        kept, dropped = align_runs(runs)
        for r, reason in dropped:
            log(f"  [drop] {r['run_id']}: {reason}")
        rows_ds, section_runs = analyse_runs(dataset, kept, args, log)
        rows += rows_ds
        section.update(section_runs)
        section["dropped_runs"] = [{"run_id": r["run_id"], "reason": w}
                                   for r, w in dropped]

    # ---- the acquisition-confound floor -------------------------------------
    section["gastropath_floor"] = main_floor(log)
    if args.probe:
        cache = (PROJECT_ROOT / "Outputs" / "cache"
                 / f"external_quality_{dataset}.csv")
        feat, features, source, why = probe_features(
            dataset, root, mapping, cache, args.probe_max_per_class,
            args.probe_seed, log)
        if feat is None:
            log(f"  probe {why}")
            section["confound_probe"] = why
        else:
            probe = run_probe(feat, features, source, args.probe_seed,
                              np.random.default_rng(args.boot_seed + 7),
                              args.n_boot, args.ci, log)
            section["confound_probe"] = probe
            section["confound_probe_cache"] = rel_to_root(cache)
            if isinstance(probe, dict):
                cmp = floor_comparison(probe, section["gastropath_floor"])
                probe["comparison_with_gastropath"] = cmp
                log(f"    floor vs GastroPath: {cmp['verdict'].split(':')[0]}")
                rows += probe_rows(dataset, probe, section["gastropath_floor"],
                                   args)
    else:
        section["confound_probe"] = na("--no-probe was passed")

    section["caveats"] = dataset_caveats(
        dataset, section.get("variants", []) or [])
    for c in section["caveats"]:
        log(f"  caveat: {c[:110]}...")
    return rows, section


def probe_rows(dataset, probe, floor, args):
    """The external floor, with the GastroPath number it should be read against."""
    ref = ""
    if isinstance(floor, dict) and "plain_mean" in floor:
        ref = (f"GastroPath comparable (plain, ungrouped) "
               f"{floor['plain_mean']:.4f}; GastroPath honest (grouped) "
               f"{floor['grouped_mean']:.4f}. ")
    shared = (f"{ref}{probe['n_classes']}-class probe on "
              f"{probe['n_images']} images, chance {probe['chance']:.4f}, "
              f"majority {probe['majority']:.4f}. Raw accuracies are not "
              f"comparable across different class counts - use "
              f"lift_over_majority ({probe['lift_over_majority']:.4f}). "
              f"Descriptors: {probe['descriptor_source']}. "
              f"{probe['grouped_cv_caveat']}")
    lo, hi = probe["accuracy_pooled_ci"]
    out = [row(dataset=dataset, analysis="confound_probe", metric="accuracy",
               model_a="quality_rf_6_descriptors", n_samples=probe["n_images"],
               estimate=probe["accuracy_pooled_oof"], ci_low=lo, ci_high=hi,
               ci_level=args.ci, ci_method="percentile bootstrap over samples",
               n_boot=args.n_boot,
               note="pooled out-of-fold predictions through compute_all. "
                    + shared)]
    cmp = probe.get("comparison_with_gastropath") or {}
    clo, chi = cmp.get("external_lift_ci", ("", ""))
    out.append(row(
        dataset=dataset, analysis="confound_probe", metric="lift_over_majority",
        model_a="quality_rf_6_descriptors", n_samples=probe["n_images"],
        estimate=probe["lift_over_majority"], ci_low=clo, ci_high=chi,
        ci_level=args.ci,
        ci_method="accuracy bootstrap CI mapped through (acc-maj)/(1-maj)",
        n_boot=args.n_boot,
        statistic=cmp.get("gastropath_plain_lift", ""),
        note=f"THE COMPARABLE NUMBER. {cmp.get('verdict', '')} statistic column "
             f"is the GastroPath plain lift. {cmp.get('uncertainty_note', '')} "
             f"{shared}"))
    lo, hi = probe["macro_f1_present_ci"]
    out.append(row(dataset=dataset, analysis="confound_probe",
                   metric="macro_f1_present", model_a="quality_rf_6_descriptors",
                   n_samples=probe["n_images"],
                   estimate=probe["macro_f1_present_pooled_oof"],
                   ci_low=lo, ci_high=hi, ci_level=args.ci,
                   ci_method="percentile bootstrap over samples",
                   n_boot=args.n_boot, note=shared))
    out.append(row(dataset=dataset, analysis="confound_probe",
                   metric="accuracy_fold_mean",
                   model_a="quality_rf_6_descriptors",
                   n_samples=probe["n_images"], n_models=len(probe["accuracy_folds"]),
                   estimate=probe["accuracy_fold_mean"],
                   statistic=probe["accuracy_fold_sd"],
                   note="fold-averaged accuracy under a PLAIN stratified split, "
                        "the exact protocol that produced the GastroPath floor, "
                        "so this is the number to compare like for like; the "
                        "statistic column is the sd over folds. " + shared))
    g = probe["grouped_cv"]
    out.append(row(
        dataset=dataset, analysis="confound_probe",
        metric="accuracy_fold_mean_dup_grouped",
        model_a="quality_rf_6_descriptors", n_samples=probe["n_images"],
        n_models=len(g["accuracy_folds"]) if isinstance(g, dict) else "",
        estimate=g["accuracy_fold_mean"] if isinstance(g, dict) else "",
        statistic=g["accuracy_fold_sd"] if isinstance(g, dict) else "",
        note=(f"exact-duplicate-grouped split; leakage gap vs plain "
              f"{g['leakage_gap']:+.4f} over {g['n_multi_image_dup_groups']} "
              f"multi-image dup_groups. {g['note']} {shared}"
              if isinstance(g, dict) else f"{g}. {probe['grouped_cv_caveat']}")))
    return out


def analyse_runs(dataset, runs, args, log=print):
    """Bootstrap CIs, model spread, and every pairwise test, for one dataset."""
    rows = []
    labels = runs[0]["labels"]
    n = len(labels)
    present = sorted(set(labels.tolist()))
    log(f"  {len(runs)} aligned run(s), {n} external samples, "
        f"{len(present)} classes present: {[CLASS_NAMES[k] for k in present]}")

    by_variant = {}
    for r in runs:
        by_variant.setdefault(r["variant"], []).append(r)
    for v in by_variant:
        by_variant[v].sort(key=lambda r: r["fold"])
    variants = sorted(by_variant)

    rng = np.random.default_rng(args.boot_seed)
    idx = boot_indices(n, args.n_boot, rng)
    macro_note = MACRO_F1_NOTE.format(k=len(present))

    # ---- one representative prediction set per variant ----------------------
    rep = {}
    for v, rs in by_variant.items():
        if args.representative == "mean_prob" and len(rs) > 1:
            probs = np.mean([r["probs"] for r in rs], axis=0)
            key = f"{v}::mean_prob(k={len(rs)})"
            how = (f"mean of the probability vectors of {len(rs)} GastroPath "
                   f"fold-checkpoints (folds {[r['fold'] for r in rs]}). This "
                   f"ensemble is NOT a model reported in T4; it is used only so "
                   f"the pairwise tests have one prediction vector per variant. "
                   f"Pass --representative single_fold to test one checkpoint.")
        else:
            pick = next((r for r in rs if r["fold"] == args.representative_fold),
                        rs[0])
            probs = pick["probs"]
            key = f"{v}::f{pick['fold']}"
            how = (f"single checkpoint {pick['run_id']}; the other "
                   f"{len(rs) - 1} fold-checkpoint(s) are reported separately")
        rep[v] = {"variant": v, "key": key, "probs": probs, "how": how,
                  "n_checkpoints": len(rs),
                  "folds": [r["fold"] for r in rs]}

    # ---- per-checkpoint bootstrap CIs and the spread ------------------------
    per_ckpt = {}
    for v, rs in by_variant.items():
        scores = {k: [] for k in CI_METRICS}
        for r in rs:
            m = all_metrics(r["probs"], labels)
            for k in CI_METRICS:
                scores[k].append(m[k])
            draws, degenerate = bootstrap_metrics(r["probs"], labels, idx)
            for k in CI_METRICS:
                lo, hi = percentile_ci(draws[k], args.ci)
                rows.append(row(
                    dataset=dataset, analysis="bootstrap_ci", metric=k,
                    model_a=f"{v}::f{r['fold']}", n_samples=n, estimate=m[k],
                    ci_low=lo, ci_high=hi, ci_level=args.ci,
                    ci_method="percentile bootstrap over test samples",
                    n_boot=args.n_boot,
                    note=BOOT_NOTE.format(n=n)
                         + (f"; {degenerate} of {args.n_boot} resamples lost a "
                            f"class" if degenerate else "")
                         + (f". {macro_note}" if k.startswith("macro_f1") else "")))
        per_ckpt[v] = scores
        if len(rs) > 1:
            for k in CI_METRICS:
                a = np.asarray(scores[k], dtype=np.float64)
                rows.append(row(
                    dataset=dataset, analysis="model_spread", metric=k,
                    model_a=f"{v}::{len(rs)} fold-checkpoints", n_samples=n,
                    n_models=len(rs), estimate=float(np.nanmean(a)),
                    statistic=float(np.nanstd(a, ddof=1)),
                    note=SPREAD_NOTE.format(n=len(rs))))
        log(f"    {v:<18} k={len(rs)}  macro_f1_present="
            f"{np.nanmean(scores['macro_f1_present']):.4f}"
            + (f" +/- {np.nanstd(scores['macro_f1_present'], ddof=1):.4f} "
               f"(model spread, not a CI)" if len(rs) > 1 else ""))

    # ---- the representative's own CI ---------------------------------------
    for v, info in rep.items():
        m = all_metrics(info["probs"], labels)
        draws, _ = bootstrap_metrics(info["probs"], labels, idx)
        info["metrics"] = m
        for k in CI_METRICS:
            lo, hi = percentile_ci(draws[k], args.ci)
            rows.append(row(
                dataset=dataset, analysis="bootstrap_ci", metric=k,
                model_a=info["key"], n_samples=n, n_models=info["n_checkpoints"],
                estimate=m[k], ci_low=lo, ci_high=hi, ci_level=args.ci,
                ci_method="percentile bootstrap over test samples",
                n_boot=args.n_boot,
                note=f"REPRESENTATIVE used for the pairwise tests. {info['how']} "
                     + BOOT_NOTE.format(n=n)
                     + (f". {macro_note}" if k.startswith("macro_f1") else "")))

    # ---- pairwise on the representatives ------------------------------------
    rows += pairwise_rows(dataset, rep, labels, idx, args, macro_note, log)

    # ---- matched per-checkpoint McNemar, as a consistency check -------------
    rows += matched_checkpoint_rows(dataset, by_variant, labels, args, log)

    # ---- the in-domain reference and the domain-shift drop ------------------
    rows += domain_shift_rows(dataset, rep, labels, idx, args, macro_note, log)

    section = {
        "runs": [{"run_id": r["run_id"], "variant": r["variant"],
                  "fold": r["fold"], "seed": r["seed"], "n": int(len(r["labels"])),
                  "run_dir": rel_to_root(r["run_dir"]),
                  "reordered_to_reference": bool(r.get("reordered"))}
                 for r in runs],
        "variants": variants,
        "n_external_samples": int(n),
        "classes_present": [CLASS_NAMES[k] for k in present],
        "classes_absent": [CLASS_NAMES[k] for k in range(NUM_CLASSES)
                           if k not in present],
        "representative": {v: {"key": i["key"], "how": i["how"]}
                           for v, i in rep.items()},
        "bootstrap": {"n_boot": args.n_boot, "level": args.ci, "seed": args.boot_seed,
                      "method": "percentile, common random numbers shared by "
                                "every model on this dataset so paired deltas "
                                "are exact"},
        "macro_f1_note": macro_note,
        "why_no_fold_tests": (
            "there is one external test set, so there are no folds to pair over; "
            "a paired t-test across the five GastroPath fold-checkpoints would "
            "test whether those five checkpoints differ, not whether the models "
            "differ on this data"),
    }
    return rows, section


def pairwise_rows(dataset, rep, labels, idx, args, macro_note, log=print):
    """McNemar, paired bootstrap delta and DeLong for every pair of variants."""
    rows = []
    pairs = list(combinations(sorted(rep), 2))
    if not pairs:
        log("    only one variant present: no pairwise test is possible")
        return rows
    fam = f"Holm over the {len(pairs)} variant pairs on {dataset}"

    mc, dl_raw, delta = [], [], []
    for a, b in pairs:
        pa, pb = rep[a]["probs"], rep[b]["probs"]
        ca = pa.argmax(1) == labels
        cb = pb.argmax(1) == labels
        mc.append(mcnemar(ca, cb))
        delta.append(paired_bootstrap_delta(pa, pb, labels, idx,
                                            args.delta_metric, args.ci))
        dl_raw.append(delong_auc_test(pa, pb, labels))

    mc_adj = holm([r["p"] for r in mc])
    delta_adj = holm([d["p"] if np.isfinite(d["p"]) else 1.0 for d in delta])

    log(f"\n  pairwise on {dataset} ({len(pairs)} pairs, {fam})")
    log(f"    {'model_a':<26}{'model_b':<26}{'n01':>6}{'n10':>6}"
        f"{'McN p':>10}{'holm':>9}{'d'+args.delta_metric[:8]:>12}")
    for (a, b), r, d, pa_, pd_ in zip(pairs, mc, delta, mc_adj, delta_adj):
        rows.append(row(
            dataset=dataset, analysis="mcnemar", metric="correct",
            model_a=rep[a]["key"], model_b=rep[b]["key"],
            n_samples=int(len(labels)), statistic=r["statistic"],
            p_value=r["p"], correction_family=fam, p_adjusted=pa_,
            note=f"n01 (A right, B wrong) = {r['n01']}, n10 = {r['n10']}; "
                 f"{r['method']}. The paired test for two classifiers on ONE "
                 f"test set; quote the Holm-adjusted p and name this family."))
        rows.append(row(
            dataset=dataset, analysis="bootstrap_delta", metric=args.delta_metric,
            model_a=rep[a]["key"], model_b=rep[b]["key"],
            n_samples=int(len(labels)), estimate=d["delta"],
            ci_low=d["ci_low"], ci_high=d["ci_high"], ci_level=args.ci,
            ci_method="paired percentile bootstrap, common random numbers",
            n_boot=args.n_boot, p_value=d["p"], correction_family=fam,
            p_adjusted=pd_,
            note=f"A minus B. McNemar tests the pattern of correct/incorrect; "
                 f"this tests the metric gap itself. The bootstrap p cannot go "
                 f"below {1.0 / args.n_boot:.4g} with {args.n_boot} draws, so "
                 f"read the CI first."
                 + (f" {macro_note}" if args.delta_metric.startswith("macro_f1")
                    else "")))
        log(f"    {rep[a]['key']:<26}{rep[b]['key']:<26}{r['n01']:>6}"
            f"{r['n10']:>6}{r['p']:>10.4f}{pa_:>9.4f}{d['delta']:>+12.4f}")

    # DeLong: one test per (pair, class) plus the pair's Stouffer summary. The
    # correction family is every per-class test on this dataset, because that is
    # the grid actually searched.
    cls_p, cls_key = [], []
    for (a, b), res in zip(pairs, dl_raw):
        for k in range(NUM_CLASSES):
            r = res["per_class"][k]
            if np.isfinite(r["p"]):
                cls_p.append(r["p"])
                cls_key.append((a, b, k))
    cls_adj = dict(zip(cls_key, holm(cls_p))) if cls_p else {}
    dl_fam = (f"Holm over the {len(cls_p)} per-class DeLong tests on {dataset} "
              f"({len(pairs)} pairs x present classes)")
    for (a, b), res in zip(pairs, dl_raw):
        for k in range(NUM_CLASSES):
            r = res["per_class"][k]
            ok = bool(np.isfinite(r["auc_a"]))
            note = (f"one-vs-rest AUC on the same external samples; "
                    f"auc_a={r['auc_a']:.4f} auc_b={r['auc_b']:.4f}. "
                    f"{r.get('note') or ''}".strip() if ok else
                    na(r.get("note") or f"class {CLASS_NAMES[k]} is absent from "
                                        f"this external test set"))
            rows.append(row(
                dataset=dataset, analysis="delong_auc",
                metric=f"auc_{CLASS_NAMES[k]}", model_a=rep[a]["key"],
                model_b=rep[b]["key"], n_samples=int(len(labels)),
                estimate=r["auc_a"] - r["auc_b"] if ok else "",
                statistic=r["z"] if np.isfinite(r["z"]) else "",
                p_value=r["p"] if np.isfinite(r["p"]) else "",
                correction_family=dl_fam if (a, b, k) in cls_adj else "",
                p_adjusted=cls_adj.get((a, b, k), ""), note=note))
        rows.append(row(
            dataset=dataset, analysis="delong_auc", metric="auc_combined",
            model_a=rep[a]["key"], model_b=rep[b]["key"],
            n_samples=int(len(labels)),
            estimate=res["auc_a"] - res["auc_b"] if np.isfinite(res["auc_a"]) else "",
            statistic=res["z"] if np.isfinite(res["z"]) else "",
            p_value=res["p"] if np.isfinite(res["p"]) else "",
            correction_family=na("Stouffer combination over non-independent "
                                 "one-vs-rest classes, so no correction family "
                                 "is defined - quote the per-class rows"),
            note=res["note"]))
    return rows


def matched_checkpoint_rows(dataset, by_variant, labels, args, log=print):
    """
    The same McNemar test done fold-checkpoint against fold-checkpoint.

    A representative built by averaging five checkpoints can hide the case where
    one checkpoint drives the whole difference, so the matched comparisons are
    reported as a consistency check: if the sign flips between checkpoints, the
    headline result is not robust. Their Holm family is their own, and it is not
    the family the headline p came from.
    """
    rows = []
    pairs = [(a, b) for a, b in combinations(sorted(by_variant), 2)]
    tests = []
    for a, b in pairs:
        fa = {r["fold"]: r for r in by_variant[a]}
        fb = {r["fold"]: r for r in by_variant[b]}
        for f in sorted(set(fa) & set(fb)):
            ca = fa[f]["probs"].argmax(1) == labels
            cb = fb[f]["probs"].argmax(1) == labels
            tests.append((a, b, f, mcnemar(ca, cb)))
    if not tests:
        return rows
    fam = (f"Holm over the {len(tests)} matched fold-checkpoint McNemar tests on "
           f"{dataset}; a SEPARATE family from the representative comparisons")
    adj = holm([t[3]["p"] for t in tests])
    for (a, b, f, r), p_adj in zip(tests, adj):
        rows.append(row(
            dataset=dataset, analysis="mcnemar_per_checkpoint", metric="correct",
            model_a=f"{a}::f{f}", model_b=f"{b}::f{f}",
            n_samples=int(len(labels)), statistic=r["statistic"], p_value=r["p"],
            correction_family=fam, p_adjusted=p_adj,
            note=f"n01={r['n01']} n10={r['n10']}; {r['method']}. Consistency "
                 f"check on the headline comparison, not an independent result: "
                 f"the {len(tests)} tests share every test image."))
    n_sig = sum(1 for p in adj if p < 0.05)
    log(f"    matched fold-checkpoint McNemar: {n_sig} of {len(tests)} "
        f"significant after Holm within that family")
    return rows


def domain_shift_rows(dataset, rep, labels, idx, args, macro_note, log=print):
    """
    The external score against the same variant's pooled in-domain score.

    The in-domain reference is the pooled 5-fold GastroPath prediction from
    significance.load_probs - the same pooling the DeLong section of T7 uses, so
    the two tables cannot disagree about what "in-domain" means. The two samples
    are disjoint images, so the drop's CI comes from independent bootstrap draws
    paired by draw index rather than from a paired resample.
    """
    rows = []
    metric = args.delta_metric
    for v, info in rep.items():
        probs_in, labels_in = load_probs(v, range(N_FOLDS))
        if probs_in is None:
            rows.append(row(
                dataset=dataset, analysis="domain_shift", metric=metric,
                model_a=info["key"], model_b=f"{v}::gastropath_pooled_cv",
                note=na(f"no stored GastroPath probs for variant {v!r}, so the "
                        f"in-domain reference cannot be computed")))
            continue
        m_in = all_metrics(probs_in, labels_in)
        idx_in = boot_indices(len(labels_in), args.n_boot,
                              np.random.default_rng(args.boot_seed + 101))
        draws_in, _ = bootstrap_metrics(probs_in, labels_in, idx_in, keys=(metric,))
        lo, hi = percentile_ci(draws_in[metric], args.ci)
        rows.append(row(
            dataset="gastropath", analysis="internal_reference", metric=metric,
            model_a=f"{v}::gastropath_pooled_cv", n_samples=int(len(labels_in)),
            n_models=N_FOLDS, estimate=m_in[metric], ci_low=lo, ci_high=hi,
            ci_level=args.ci, ci_method="percentile bootstrap over samples",
            n_boot=args.n_boot,
            note="pooled out-of-fold GastroPath predictions (each image scored by "
                 "the fold in which it was test), read with "
                 "significance.load_probs so this matches T7. The CI is over "
                 "images, not folds."))

        draws_ex, _ = bootstrap_metrics(info["probs"], labels, idx, keys=(metric,))
        d = draws_ex[metric] - draws_in[metric]
        dlo, dhi = percentile_ci(d, args.ci)
        drop = info["metrics"][metric] - m_in[metric]
        rows.append(row(
            dataset=dataset, analysis="domain_shift", metric=metric,
            model_a=info["key"], model_b=f"{v}::gastropath_pooled_cv",
            n_samples=int(len(labels)), estimate=drop, ci_low=dlo, ci_high=dhi,
            ci_level=args.ci,
            ci_method="difference of independent bootstrap draws, paired by draw "
                      "index (the two image sets are disjoint, so a paired "
                      "resample would be wrong)",
            n_boot=args.n_boot,
            note=f"external minus in-domain. The two scores are computed over "
                 f"different class sets when the mapping drops a class, so this "
                 f"is a drop under the mapping, not a like-for-like drop. "
                 f"{macro_note}"))
        log(f"    {v:<18} {metric}: external {info['metrics'][metric]:.4f} "
            f"vs in-domain {m_in[metric]:.4f}  drop {drop:+.4f} "
            f"[{dlo:+.4f}, {dhi:+.4f}]")
    return rows


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    choices=list(DATASETS))
    ap.add_argument("--runs-dir", nargs="+", type=Path, default=None,
                    help="where to look for external runs; default is "
                         "Outputs/runs and Outputs/external. Point it elsewhere "
                         "to exercise the pairwise machinery without reading the "
                         "real run store")
    ap.add_argument("--n-boot", type=int, default=1000,
                    help="bootstrap resamples; the two-sided bootstrap p cannot "
                         "go below 1/n-boot")
    ap.add_argument("--ci", type=float, default=0.95, help="CI level")
    ap.add_argument("--boot-seed", type=int, default=42)
    ap.add_argument("--delta-metric", default="macro_f1_present",
                    help="metric for the paired delta and the domain-shift drop")
    ap.add_argument("--representative", default="mean_prob",
                    choices=("mean_prob", "single_fold"),
                    help="which prediction vector stands for a variant in the "
                         "pairwise tests")
    ap.add_argument("--representative-fold", type=int, default=0)
    ap.add_argument("--probe", dest="probe", action="store_true", default=True,
                    help="recompute the acquisition-confound floor externally")
    ap.add_argument("--no-probe", dest="probe", action="store_false")
    ap.add_argument("--probe-max-per-class", type=int, default=0,
                    help="cap images per external folder; 0 = all. A non-zero "
                         "cap makes the probe a smoke test, and it is labelled "
                         "as one in the JSON")
    ap.add_argument("--probe-seed", type=int, default=0)
    ap.add_argument("--self-test", action="store_true",
                    help="run the synthetic checks on McNemar and the bootstrap")
    ap.add_argument("--out-dir", type=Path,
                    default=PROJECT_ROOT / "Outputs" / "tables")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
        "why_this_module_exists": (
            "an external set evaluated zero-shot is ONE test set, so fold-level "
            "paired tests do not apply. Everything here resamples or pairs over "
            "test samples: bootstrap CIs, McNemar, DeLong, paired bootstrap "
            "deltas. Five GastroPath fold-checkpoints scored on the same "
            "external images are five models on one test set, never five folds "
            "of the external data."),
        "settings": {"n_boot": args.n_boot, "ci": args.ci,
                     "boot_seed": args.boot_seed,
                     "delta_metric": args.delta_metric,
                     "representative": args.representative,
                     "probe_max_per_class": args.probe_max_per_class,
                     "runs_dir": [rel_to_root(p) for p in args.runs_dir]
                                 if args.runs_dir else "default "
                                 "(Outputs/runs, Outputs/external)"},
        "datasets": {},
    }

    if args.self_test:
        st_rows, st = self_test(log=print)
        rows += st_rows
        report["self_test"] = st
    else:
        report["self_test"] = na("--self-test was not passed")

    for ds in args.datasets:
        print(f"\n=== {ds} ===")
        ds_rows, section = analyse_dataset(ds, args, log=print)
        rows += ds_rows
        report["datasets"][ds] = section

    smoke = []
    if args.n_boot < 500:
        smoke.append(f"{args.n_boot} bootstrap resamples")
    if args.runs_dir:
        smoke.append(f"runs read from {[rel_to_root(p) for p in args.runs_dir]} "
                     f"instead of the project run store, so these are not the "
                     f"project's results")
    if args.probe and args.probe_max_per_class:
        smoke.append(f"probe capped at {args.probe_max_per_class} images per "
                     f"external folder, which also changes the majority baseline")
    report["smoke_test"] = bool(smoke)
    report["smoke_test_reason"] = "; ".join(smoke) or "full settings"

    df = pd.DataFrame(rows, columns=list(T12_COLUMNS))
    csv_path = args.out_dir / "T12_external_stats.csv"
    df.to_csv(csv_path, index=False)
    json_path = args.out_dir / "T12_external_stats.json"
    json_path.write_text(json.dumps(report, indent=2, default=str) + "\n")

    print(f"\nwrote {csv_path}  ({len(df)} row(s))")
    if df.empty:
        print("  the file has the T12 header and no rows: nothing could be "
              "computed. See the JSON for why.")
    else:
        print("  " + ", ".join(f"{k}={v}" for k, v in
                               df.analysis.value_counts().sort_index().items()))
    print(f"wrote {json_path}")

    probes = {ds: s["confound_probe"] for ds, s in report["datasets"].items()
              if isinstance(s.get("confound_probe"), dict)}
    if probes:
        gp = next(iter(probes.values()))["comparison_with_gastropath"]
        print(f"\nacquisition-confound floor, lift over majority "
              f"= (acc - majority) / (1 - majority)")
        print(f"  {'dataset':<16}{'k':>3}{'n':>7}{'acc':>8}{'major':>8}"
              f"{'lift':>8}{'lift 95% CI':>20}")
        if "gastropath_plain_lift" in gp:
            print(f"  {'gastropath':<16}{5:>3}{4598:>7}"
                  f"{gp['gastropath_plain_accuracy']:>8.4f}"
                  f"{gp['gastropath_majority']:>8.4f}"
                  f"{gp['gastropath_plain_lift']:>8.4f}"
                  f"{'reference (plain CV)':>20}")
        for ds, p in probes.items():
            c = p["comparison_with_gastropath"]
            ci = c.get("external_lift_ci", [float('nan')] * 2)
            print(f"  {ds:<16}{p['n_classes']:>3}{p['n_images']:>7}"
                  f"{p['accuracy_pooled_oof']:>8.4f}{p['majority']:>8.4f}"
                  f"{p['lift_over_majority']:>8.4f}"
                  f"{f'[{ci[0]:.4f}, {ci[1]:.4f}]':>20}")
        for ds, p in probes.items():
            print(f"  {ds}: {p['comparison_with_gastropath']['verdict']}")

    if report["smoke_test"]:
        print(f"  SMOKE TEST: {report['smoke_test_reason']}")
    if args.self_test and report["self_test"]["n_failed"]:
        print(f"  SELF-TEST FAILED: {report['self_test']['n_failed']} case(s)")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
