"""
Evaluation metrics for defect prediction (IEEE-style full suite + effort-aware).

This package lives at ``research_pipeline/evaluation/`` (submodule) so imports are
``from research_pipeline.evaluation import compute_metrics``.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_calibration_error(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) with equally spaced bins on [0,1]."""
    y_true = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_proba).ravel().astype(float)
    p = np.clip(p, 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi) if i < n_bins - 1 else (p >= lo) & (p <= hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_true[mask] == (p[mask] >= 0.5)))
        conf = float(np.mean(p[mask]))
        ece += float(np.mean(mask)) * abs(acc - conf)
    return float(ece)


def extract_proba(y_proba: np.ndarray | None) -> np.ndarray | None:
    """
    Return a 1D positive-class probability vector from ``predict_proba`` output.

    Handles shapes ``(n,)``, ``(n, 1)``, and ``(n, k)`` (takes column 1 when ``k >= 2``).

    Args:
        y_proba: Raw classifier probability output, or ``None``.

    Returns:
        1D array of length ``n``, or ``None`` if input is ``None``.
    """
    if y_proba is None:
        return None
    p = np.asarray(y_proba, dtype=float)
    if p.ndim == 1:
        return p.ravel()
    if p.ndim == 2 and p.shape[1] == 1:
        return p[:, 0].ravel()
    if p.ndim == 2 and p.shape[1] >= 2:
        return p[:, 1].ravel()
    return p.ravel()


def convergence_speed(fitness_history: list[float], threshold_ratio: float = 0.95) -> int:
    """First iteration index where fitness >= threshold_ratio * final_fitness."""
    if not fitness_history:
        return 0
    final_fit = float(fitness_history[-1])
    if final_fit == 0:
        return 0
    thr = float(threshold_ratio) * final_fit
    for i, f in enumerate(fitness_history):
        if float(f) >= thr:
            return int(i)
    return int(len(fitness_history) - 1)


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    """
    Full metric dict for IEEE-style reporting.
    sensitivity = recall (positive class); specificity = TN / (TN + FP).
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred).ravel().astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    out: dict = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        # Defect (positive) class only — the convention in the SDP literature, and the
        # only variant that is not dominated by the majority non-defective class.
        "precision_defect": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_defect": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_defect": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": spec,
        "g_mean": float(np.sqrt(max(0.0, sens * spec))),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "auc_roc": 0.0,
        "auc_pr": 0.0,
        "brier": 0.0,
        "ece": 0.0,
    }

    if y_proba is not None:
        y_proba_1d = extract_proba(y_proba)
        if y_proba_1d is None:
            y_proba_1d = np.zeros(len(y_true), dtype=float)
        y_proba = np.clip(np.asarray(y_proba_1d, dtype=float).ravel(), 0.0, 1.0)
        try:
            out["auc_roc"] = float(roc_auc_score(y_true, y_proba))
        except Exception:
            out["auc_roc"] = 0.0
        try:
            out["auc_pr"] = float(average_precision_score(y_true, y_proba))
        except Exception:
            out["auc_pr"] = 0.0
        try:
            out["brier"] = float(brier_score_loss(y_true, y_proba))
        except Exception:
            out["brier"] = 0.0
        try:
            out["ece"] = float(expected_calibration_error(y_true, y_proba, n_bins=10))
        except Exception:
            out["ece"] = 0.0

    return out


def compute_effort_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Effort-aware metrics: popt, recall_at_20, IFA."""
    y_true = np.asarray(y_true).ravel().astype(int)
    y_prob = np.asarray(y_prob).ravel().astype(float)
    n = len(y_true)
    if n == 0:
        return {"popt": 0.0, "recall_at_20": 0.0, "ifa": 0.0}

    order = np.argsort(-y_prob)
    y_sorted = y_true[order]

    defects = int(np.sum(y_true == 1))
    if defects == 0:
        return {"popt": 1.0, "recall_at_20": 0.0, "ifa": float(np.sum(y_sorted == 0))}

    optimal = np.zeros(n)
    cum_def = 0
    for i in range(n):
        if i < defects:
            cum_def += 1
        optimal[i] = cum_def / defects

    cum_def = 0
    actual = np.zeros(n)
    for i in range(n):
        if y_sorted[i] == 1:
            cum_def += 1
        actual[i] = cum_def / defects

    popt = float(np.trapz(actual, dx=1.0 / max(n, 1)) / (np.trapz(optimal, dx=1.0 / max(n, 1)) + 1e-12))

    top_k = max(1, int(np.ceil(0.2 * n)))
    caught_top = int(np.sum(y_sorted[:top_k] == 1))
    recall_at_20 = float(caught_top / defects)

    ifa = 0
    for i in range(n):
        if y_sorted[i] == 1:
            break
        ifa += 1
    return {"popt": popt, "recall_at_20": recall_at_20, "ifa": float(ifa)}


def aggregate_fold_metrics(metrics_list: list[dict]) -> dict:
    """Mean ± std for each numeric metric across folds."""
    if not metrics_list:
        return {}
    keys = [k for k in metrics_list[0].keys() if isinstance(metrics_list[0][k], (int, float, np.floating, np.integer))]
    out = {}
    for k in keys:
        vals = [float(m[k]) for m in metrics_list if k in m and isinstance(m[k], (int, float, np.floating, np.integer))]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        out[k] = {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}
    return out


def format_for_latex(
    aggregated: dict,
    best_value_per_metric: dict[str, float] | None = None,
    decimals: int = 4,
) -> dict[str, str]:
    """Format aggregated metrics as strings; wrap best with \\textbf{} for LaTeX."""
    fmt = {}
    for metric, stats in aggregated.items():
        if not isinstance(stats, dict) or "mean" not in stats:
            continue
        m, s = stats["mean"], stats["std"]
        s_str = f"{m:.{decimals}f} \\pm {s:.{decimals}f}"
        if best_value_per_metric and metric in best_value_per_metric:
            if abs(m - best_value_per_metric[metric]) < 1e-9:
                s_str = f"\\textbf{{{s_str}}}"
        fmt[metric] = s_str
    return fmt


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
    *,
    fitness_history: list[float] | None = None,
) -> dict:
    """Backward-compatible metrics dict for main_pipeline / Friedman."""
    full = compute_all_metrics(y_true, y_pred, y_proba)
    res = dict(full)
    # Headline precision/recall/F1 refer to the defect class throughout the paper.
    res["precision"] = res["precision_defect"]
    res["recall"] = res["recall_defect"]
    res["f1"] = res["f1_defect"]
    res["roc_auc"] = res["auc_roc"]
    res["pfa"] = res["fpr"]

    if y_proba is not None:
        pr = extract_proba(y_proba)
        if pr is not None and len(pr) == len(np.asarray(y_true).ravel()):
            eff = compute_effort_metrics(y_true, pr)
            res["popt"] = float(eff["popt"])
            res["recall_at_20"] = float(eff["recall_at_20"])
            res["ifa"] = float(eff["ifa"])

    if fitness_history is not None:
        res["convergence_iter"] = int(convergence_speed(list(fitness_history)))
    else:
        res["convergence_iter"] = 0
    return res
