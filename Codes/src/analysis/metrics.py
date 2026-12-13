"""
The metric suite. Every number in the paper comes from here.

There is exactly one definition of each metric in the project, because a metric
that is reimplemented locally in a figure script eventually disagrees with the
table it is supposed to illustrate. RunWriter.finish calls compute_all; figures
and the Excel report read the stored result. Nothing recomputes.

Conventions that differ between papers, fixed here and stated in the docstrings:
  * Brier is the multi-class sum-of-squares form, mean over samples of
    sum_k (p_k - y_k)^2, so its range is [0, 2].
  * ECE bins on max-probability confidence with ECE_BINS equal-width bins.
  * A class absent from `labels` yields nan for its AUC and is excluded from the
    macro average rather than crashing or silently scoring 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import COST_MATRIX, ECE_BINS, NUM_CLASSES  # noqa: E402

EPS = 1e-12


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------

def reliability_curve(probs: np.ndarray, labels: np.ndarray,
                      n_bins: int = ECE_BINS):
    """
    Equal-width confidence bins over max predicted probability.

    Returns (bin_confidence, bin_accuracy, bin_count), each length n_bins, with
    nan in empty bins so a plot shows a gap instead of inventing a point at zero.
    The R10 reliability diagram and the ECE in T9 both call this, so they cannot
    disagree.
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right-closed bins, so a confidence of exactly 1.0 lands in the last bin
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)

    bin_conf = np.full(n_bins, np.nan)
    bin_acc = np.full(n_bins, np.nan)
    bin_cnt = np.zeros(n_bins, dtype=np.int64)
    for b in range(n_bins):
        m = idx == b
        bin_cnt[b] = int(m.sum())
        if bin_cnt[b]:
            bin_conf[b] = conf[m].mean()
            bin_acc[b] = correct[m].mean()
    return bin_conf, bin_acc, bin_cnt


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = ECE_BINS) -> tuple[float, float]:
    """Returns (ECE, MCE) - the count-weighted mean gap and the worst gap."""
    bc, ba, cnt = reliability_curve(probs, labels, n_bins)
    filled = cnt > 0
    if not filled.any():
        return float("nan"), float("nan")
    gaps = np.abs(ba[filled] - bc[filled])
    w = cnt[filled] / cnt.sum()
    return float((w * gaps).sum()), float(gaps.max())


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    Multi-class Brier score: mean over samples of sum_k (p_k - y_k)^2.

    Range [0, 2]. Some papers report this divided by the number of classes or
    only the target-class term; those numbers are not comparable to this one.
    """
    onehot = np.zeros_like(probs, dtype=np.float64)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs.astype(np.float64) - onehot) ** 2).sum(axis=1).mean())


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels].astype(np.float64), EPS, 1.0)
    return float(-np.log(p).mean())


# --------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------

def expected_cost(probs: np.ndarray, labels: np.ndarray,
                  cost_matrix=None) -> float:
    """
    Mean clinical cost of the hard decisions, cost[true][argmax].

    This is the metric the cost-sensitive loss is meant to improve, so it is
    reported alongside accuracy. A model can be less accurate yet clinically
    better if the errors it does make are the cheap ones.
    """
    if cost_matrix is None:
        return float("nan")
    C = np.asarray(cost_matrix, dtype=np.float64)
    return float(C[labels, probs.argmax(axis=1)].mean())


# --------------------------------------------------------------------------
# AUC with absent-class handling
# --------------------------------------------------------------------------

def per_class_auc(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    One-vs-rest ROC AUC per class; nan where the class is absent from `labels`.

    An absent class makes OvR AUC undefined, not zero. Returning nan and
    excluding it from the average keeps a fold with a missing rare class from
    silently dragging the reported AUC down.
    """
    out = np.full(NUM_CLASSES, np.nan)
    for k in range(NUM_CLASSES):
        y = (labels == k).astype(np.int64)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        out[k] = roc_auc_score(y, probs[:, k])
    return out


# --------------------------------------------------------------------------
# DeLong test  -  the statistical backbone of T7
# --------------------------------------------------------------------------

def _midrank(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, as DeLong's covariance estimator requires."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    tmp = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i
        while j < n - 1 and xs[j + 1] == xs[i]:
            j += 1
        tmp[i:j + 1] = 0.5 * (i + j) + 1.0        # 1-based midrank
        i = j + 1

    out = np.empty(n, dtype=np.float64)
    out[order] = tmp
    return out


def _fast_delong(preds: np.ndarray, n_pos: int):
    """
    DeLong's estimator of the AUCs and their covariance for k correlated scores.

    `preds` is (k, N) with the n_pos positive cases first. Returns (aucs (k,),
    cov (k, k)). This is the standard fast algorithm - Sun & Xu (2014) - which
    computes the structural components from midranks in O(N log N) instead of
    the O(N^2) pairwise form.
    """
    m, n = n_pos, preds.shape[1] - n_pos
    pos = preds[:, :m]
    neg = preds[:, m:]
    k = preds.shape[0]

    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(preds[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    cov = np.atleast_2d(cov)
    return aucs, cov


def delong_auc_test(probs_a: np.ndarray, probs_b: np.ndarray,
                    labels: np.ndarray, class_idx: int | None = None) -> dict:
    """
    DeLong test for two correlated ROC AUCs on the SAME samples.

    Two models evaluated on one test set produce correlated AUCs, so an unpaired
    test overstates the p-value. DeLong accounts for the correlation, which is
    why it is the standard for this comparison and why the run artifacts store
    per-sample probabilities rather than just summary AUCs.

    With class_idx=None the test is applied per class one-vs-rest and the
    returned dict carries both the per-class results and a combined summary
    using Stouffer's method on the per-class z scores. Fisher/Stouffer combining
    assumes independence across classes, which one-vs-rest splits of the same
    labels violate; the combined p is therefore reported as indicative and the
    per-class values are what should be quoted.
    """
    labels = np.asarray(labels)
    if class_idx is not None:
        y = (labels == class_idx).astype(np.int64)
        if y.sum() == 0 or y.sum() == len(y):
            return {"auc_a": np.nan, "auc_b": np.nan, "z": np.nan, "p": np.nan,
                    "note": f"class {class_idx} absent"}
        order = np.argsort(-y, kind="mergesort")       # positives first
        preds = np.vstack([probs_a[order, class_idx], probs_b[order, class_idx]])
        aucs, cov = _fast_delong(preds, int(y.sum()))
        var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
        if var <= 0:
            # Zero variance has two very different causes and conflating them
            # would be dishonest. Identical score vectors genuinely mean the
            # models are indistinguishable, so p=1 is correct. But a degenerate
            # score vector - e.g. a model that outputs the same probability for
            # every sample - also collapses the variance while the AUCs differ
            # wildly; reporting p=1 there would claim equivalence between a
            # perfect and a useless model. That case is undefined, not equal.
            if abs(aucs[0] - aucs[1]) < 1e-6:
                return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
                        "z": 0.0, "p": 1.0, "note": "identical scores"}
            return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
                    "z": np.nan, "p": np.nan,
                    "note": "degenerate: zero variance but AUCs differ "
                            f"({aucs[0]:.3f} vs {aucs[1]:.3f}); DeLong "
                            "undefined, at least one score vector is constant"}
        z = float((aucs[0] - aucs[1]) / np.sqrt(var))
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": z,
                "p": float(2.0 * stats.norm.sf(abs(z))), "note": ""}

    per_class = {}
    zs = []
    for k in range(NUM_CLASSES):
        r = delong_auc_test(probs_a, probs_b, labels, class_idx=k)
        per_class[k] = r
        if np.isfinite(r["z"]):
            zs.append(r["z"])

    if zs:
        z_comb = float(np.sum(zs) / np.sqrt(len(zs)))       # Stouffer
        p_comb = float(2.0 * stats.norm.sf(abs(z_comb)))
    else:
        z_comb, p_comb = np.nan, np.nan

    finite = [(v["auc_a"], v["auc_b"]) for v in per_class.values()
              if np.isfinite(v["auc_a"])]
    return {
        "auc_a": float(np.mean([a for a, _ in finite])) if finite else np.nan,
        "auc_b": float(np.mean([b for _, b in finite])) if finite else np.nan,
        "z": z_comb, "p": p_comb,
        "per_class": per_class,
        "note": "combined p via Stouffer over one-vs-rest classes; quote "
                "per-class values, the classes are not independent",
    }


# --------------------------------------------------------------------------
# fold-level significance  -  the other half of T7
# --------------------------------------------------------------------------

def paired_fold_tests(scores_a, scores_b) -> dict:
    """
    Paired t-test and Wilcoxon signed-rank over per-fold scores.

    Requires the two models to have been evaluated on identical folds, which is
    exactly why the splits are frozen. With 5 folds these tests have very low
    power, so the effect size is reported alongside and both should be quoted;
    a non-significant p at n=5 is not evidence of equivalence.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"fold count mismatch: {a.shape} vs {b.shape}")
    n = len(a)
    out = {"n_folds": n, "mean_a": float(a.mean()), "mean_b": float(b.mean()),
           "mean_diff": float((a - b).mean())}
    if n < 3:
        out.update({"t_stat": np.nan, "t_p": np.nan, "w_stat": np.nan,
                    "w_p": np.nan, "cohens_d": np.nan,
                    "note": "insufficient folds"})
        return out

    t, tp = stats.ttest_rel(a, b)
    d = a - b
    sd = d.std(ddof=1)
    out.update({"t_stat": float(t), "t_p": float(tp),
                "cohens_d": float(d.mean() / sd) if sd > 0 else np.nan})
    if np.allclose(d, 0):
        out.update({"w_stat": 0.0, "w_p": 1.0, "note": "identical scores"})
    else:
        try:
            w, wp = stats.wilcoxon(a, b)
            out.update({"w_stat": float(w), "w_p": float(wp), "note": ""})
        except ValueError as exc:
            out.update({"w_stat": np.nan, "w_p": np.nan, "note": str(exc)})
    return out


# --------------------------------------------------------------------------
# confusion
# --------------------------------------------------------------------------

def confusion(probs: np.ndarray, labels: np.ndarray,
              normalise: str | None = None) -> np.ndarray:
    """normalise: None | 'true' (row) | 'pred' (column) | 'all'."""
    return confusion_matrix(labels, probs.argmax(axis=1),
                            labels=list(range(NUM_CLASSES)),
                            normalize=normalise)


# --------------------------------------------------------------------------
# the single entry point
# --------------------------------------------------------------------------

def compute_all(probs: np.ndarray, labels: np.ndarray, cost_matrix=None,
                uncertainty=None) -> dict:
    """
    Every scalar metric for one run. See contracts._metric_names for the keys.

    probs (N, 5) float, rows summing to 1; labels (N,) int in 0..4.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels).astype(np.int64)

    if probs.ndim != 2 or probs.shape[1] != NUM_CLASSES:
        raise ValueError(f"probs must be (N, {NUM_CLASSES}), got {probs.shape}")
    if len(probs) != len(labels):
        raise ValueError(f"probs/labels length mismatch: "
                         f"{len(probs)} vs {len(labels)}")
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise ValueError(f"labels outside 0..{NUM_CLASSES - 1}")
    rowsum = probs.sum(axis=1)
    if not np.allclose(rowsum, 1.0, atol=1e-3):
        raise ValueError("probs rows must sum to 1 "
                         f"(worst deviation {np.abs(rowsum - 1).max():.4g})")

    pred = probs.argmax(axis=1)
    p, r, f1, sup = precision_recall_fscore_support(
        labels, pred, labels=list(range(NUM_CLASSES)), zero_division=0)
    aucs = per_class_auc(probs, labels)
    ece, mce = expected_calibration_error(probs, labels)

    # Weighted AUC uses support as the weight, over the classes that are defined.
    ok = np.isfinite(aucs)
    auc_macro = float(np.nanmean(aucs)) if ok.any() else float("nan")
    auc_weighted = (float(np.average(aucs[ok], weights=sup[ok]))
                    if ok.any() and sup[ok].sum() > 0 else float("nan"))

    out = {
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=sup)) if sup.sum() else 0.0,
        "auc_macro_ovr": auc_macro,
        "auc_weighted_ovr": auc_weighted,
        "ece": ece,
        "mce": mce,
        "brier": brier_score(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
        "expected_cost": expected_cost(probs, labels, cost_matrix),
        "mean_uncertainty": (float(np.mean(uncertainty))
                             if uncertainty is not None else float("nan")),
    }
    for k in range(NUM_CLASSES):
        out[f"precision_{k}"] = float(p[k])
        out[f"recall_{k}"] = float(r[k])
        out[f"f1_{k}"] = float(f1[k])
        out[f"support_{k}"] = int(sup[k])
        out[f"auc_{k}"] = float(aucs[k])
    return out


__all__ = ["compute_all", "confusion", "reliability_curve",
           "expected_calibration_error", "brier_score",
           "negative_log_likelihood", "expected_cost", "per_class_auc",
           "delong_auc_test", "paired_fold_tests", "COST_MATRIX"]
