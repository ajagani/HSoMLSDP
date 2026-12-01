"""
Statistical tests for comparing methods: Wilcoxon signed-rank, Friedman, Nemenyi post-hoc.
"""

import os

import numpy as np
from scipy import stats
from dataclasses import dataclass


def wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Paired Wilcoxon signed-rank test. x, y: 1d arrays (e.g. metric per dataset for method A and B).
    Returns {"statistic", "p_value"}.
    """
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if len(x) != len(y):
        raise ValueError("x and y must have same length")
    try:
        stat, p = stats.wilcoxon(x, y)
        return {"statistic": float(stat), "p_value": float(p)}
    except Exception:
        return {"statistic": np.nan, "p_value": np.nan}


def friedman_test(performance_matrix: np.ndarray) -> dict:
    """
    performance_matrix: shape (n_datasets, n_methods). Each row is one dataset, each column one method.
    Returns {"statistic", "p_value"}.
    """
    M = np.asarray(performance_matrix)
    try:
        stat, p = stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
        return {"statistic": float(stat), "p_value": float(p)}
    except Exception:
        return {"statistic": np.nan, "p_value": np.nan}


def nemenyi_posthoc(performance_matrix: np.ndarray, method_names: list = None) -> np.ndarray:
    """
    Nemenyi post-hoc test after Friedman. performance_matrix: (n_datasets, n_methods).
    Returns matrix of p-values (reject null that methods have same performance).
    """
    M = np.asarray(performance_matrix)
    n_methods = int(M.shape[1])
    if n_methods < 3:
        return np.full((n_methods, n_methods), np.nan)
    try:
        import scikit_posthocs as sp
        import pandas as pd
        df = pd.DataFrame(M, columns=method_names or [str(j) for j in range(M.shape[1])])
        return sp.posthoc_nemenyi_friedman(df).values
    except ImportError:
        return np.full((performance_matrix.shape[1], performance_matrix.shape[1]), np.nan)
    except Exception:
        return np.full((performance_matrix.shape[1], performance_matrix.shape[1]), np.nan)


# Nemenyi critical values q_{0.05} already divided by sqrt(2), indexed by number of methods.
_NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
    10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426,
    17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544,
}


def nemenyi_critical_difference(k: int, n_datasets: int, alpha: float = 0.05) -> float:
    """
    Critical difference for the Nemenyi post-hoc test.

    ``CD = q_alpha * sqrt(k(k+1) / 6N)``. ``q_alpha`` comes from the studentized
    range distribution when SciPy exposes it, otherwise from the standard
    tabulated values for alpha=0.05.
    """
    k = int(k)
    n_datasets = max(int(n_datasets), 1)
    q = None
    if abs(float(alpha) - 0.05) < 1e-9:
        q = _NEMENYI_Q05.get(k)
    if q is None:
        try:
            from scipy.stats import studentized_range

            q = float(studentized_range.ppf(1.0 - float(alpha), k, np.inf)) / np.sqrt(2.0)
        except Exception:
            q = _NEMENYI_Q05.get(min(k, 20), 3.544)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n_datasets)))


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cohen's d for paired samples (using pooled std).
    """
    x = np.asarray(x).ravel().astype(float)
    y = np.asarray(y).ravel().astype(float)
    if len(x) < 2 or len(y) < 2:
        return 0.0
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled = ((nx - 1) * vx + (ny - 1) * vy) / max(nx + ny - 2, 1)
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / np.sqrt(pooled))


@dataclass(frozen=True)
class ScottKnottResult:
    ranks: dict[str, int]
    ordered_means: list[tuple[str, float]]


def scott_knott_esd(
    results_dict: dict[str, list[float]],
    *,
    alpha: float = 0.05,
    effect_size_threshold: float = 0.147,
) -> ScottKnottResult:
    """
    Scott-Knott ESD-style grouping (pragmatic implementation).

    - Splits methods recursively by mean performance.
    - Accepts a split only if (Wilcoxon p < alpha) AND (|Cohen's d| > threshold).
    - Assigns rank groups starting at 1 (best).
    """
    methods = [(m, np.asarray(v, dtype=float).ravel()) for m, v in results_dict.items() if len(v) > 0]
    methods.sort(key=lambda t: float(np.mean(t[1])), reverse=True)

    def _can_split(a: list[tuple[str, np.ndarray]], b: list[tuple[str, np.ndarray]]) -> bool:
        # Compare best-of-left vs best-of-right using paired Wilcoxon if lengths align; else Mann-Whitney.
        xa = a[0][1]
        xb = b[0][1]
        try:
            if len(xa) == len(xb):
                p = float(stats.wilcoxon(xa, xb).pvalue)
            else:
                p = float(stats.mannwhitneyu(xa, xb, alternative="two-sided").pvalue)
        except Exception:
            p = 1.0
        d = abs(cohens_d(xa, xb))
        return (p < float(alpha)) and (d > float(effect_size_threshold))

    groups: list[list[tuple[str, np.ndarray]]] = []

    def _recurse(items: list[tuple[str, np.ndarray]]):
        if len(items) <= 1:
            groups.append(items)
            return
        # Try all split points; choose one with max between-group mean diff.
        best_split = None
        best_gap = -np.inf
        for k in range(1, len(items)):
            left = items[:k]
            right = items[k:]
            gap = float(np.mean([np.mean(v) for _, v in left]) - np.mean([np.mean(v) for _, v in right]))
            if gap > best_gap:
                best_gap = gap
                best_split = (left, right)
        left, right = best_split
        if _can_split(left, right):
            _recurse(left)
            _recurse(right)
        else:
            groups.append(items)

    _recurse(methods)

    # Sort groups by mean descending; assign ranks.
    groups.sort(key=lambda g: float(np.mean([np.mean(v) for _, v in g])), reverse=True)
    ranks: dict[str, int] = {}
    for rank, g in enumerate(groups, start=1):
        for m, _ in g:
            ranks[m] = int(rank)
    ordered_means = [(m, float(np.mean(v))) for m, v in methods]
    return ScottKnottResult(ranks=ranks, ordered_means=ordered_means)


def run_friedman_test(results_matrix: np.ndarray) -> dict:
    """
    Friedman test. results_matrix shape (n_datasets, n_algorithms).
    Returns statistic, p_value, reject_null at alpha=0.05.
    """
    M = np.asarray(results_matrix, dtype=float)
    if M.ndim != 2 or M.shape[1] < 2:
        return {"statistic": np.nan, "p_value": np.nan, "reject_null": False}
    try:
        stat, p = stats.friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
        pv = float(p)
        return {
            "statistic": float(stat),
            "p_value": pv,
            "reject_null": bool(pv < 0.05),
        }
    except Exception:
        return {"statistic": np.nan, "p_value": np.nan, "reject_null": False}


def run_nemenyi_test(results_matrix: np.ndarray, method_names: list[str] | None = None):
    """Pairwise Nemenyi p-values as DataFrame when scikit-posthocs is installed."""
    import pandas as pd

    M = np.asarray(results_matrix, dtype=float)
    cols = method_names or [f"m{j}" for j in range(M.shape[1])]
    df = pd.DataFrame(M, columns=cols)
    if M.shape[1] < 3:
        return pd.DataFrame(np.nan, index=cols, columns=cols)
    try:
        import scikit_posthocs as sp  # type: ignore

        return sp.posthoc_nemenyi_friedman(df)
    except Exception:
        return pd.DataFrame(np.nan, index=cols, columns=cols)


def run_cohens_d_pairwise(results_dict: dict[str, list[float]]):
    """
    Pairwise Cohen's d (independent-sample style on aligned score vectors).

    Args:
        results_dict: Method name -> scores (same length across methods after trim).

    Returns:
        Symmetric DataFrame of Cohen's d values.
    """
    import pandas as pd

    names = list(results_dict.keys())
    n = len(names)
    mat = np.zeros((n, n), dtype=float)
    vecs = {m: np.asarray(results_dict[m], dtype=float).ravel() for m in names}
    L = min(len(v) for v in vecs.values()) if vecs else 0
    for m in vecs:
        vecs[m] = vecs[m][:L]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                mat[i, j] = 0.0
            else:
                mat[i, j] = cohens_d(vecs[a], vecs[b])
    return pd.DataFrame(mat, index=names, columns=names)


def run_wilcoxon_pairwise(results_dict: dict[str, list[float]], alpha: float = 0.05):
    """
    Pairwise Wilcoxon signed-rank on aligned score vectors per algorithm.
    results_dict: algo -> list of scores (same length across algos).
    Returns DataFrame of p-values.
    """
    import pandas as pd

    names = list(results_dict.keys())
    n = len(names)
    mat = np.ones((n, n), dtype=float)
    vecs = {m: np.asarray(results_dict[m], dtype=float).ravel() for m in names}
    L = min(len(v) for v in vecs.values()) if vecs else 0
    for m in vecs:
        vecs[m] = vecs[m][:L]
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i >= j:
                continue
            try:
                _, p = stats.wilcoxon(vecs[a], vecs[b])
                mat[i, j] = mat[j, i] = float(p)
            except Exception:
                mat[i, j] = mat[j, i] = 1.0
    return pd.DataFrame(mat, index=names, columns=names)


def cohens_d_with_label(scores_a: np.ndarray, scores_b: np.ndarray) -> tuple[float, str]:
    """Cohen's d for two samples; label effect size."""
    d = float(cohens_d(scores_a, scores_b))
    label = "negligible"
    ad = abs(d)
    if ad > 0.8:
        label = "large"
    elif ad > 0.5:
        label = "medium"
    elif ad > 0.2:
        label = "small"
    return d, label


def plot_critical_difference_diagram(
    mean_ranks: dict[str, float],
    cd: float,
    output_path: str,
    *,
    dpi: int = 300,
) -> None:
    """
    Classic critical difference diagram (Demsar style).
    mean_ranks: lower rank = better. cd: critical difference from Nemenyi.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algos = sorted(mean_ranks.keys(), key=lambda k: mean_ranks[k])
    ranks = [mean_ranks[a] for a in algos]
    n = len(algos)
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.35 * n)), dpi=dpi)
    y_pos = np.arange(n)
    ax.scatter(ranks, y_pos, color="black", s=40, zorder=3)
    for i, name in enumerate(algos):
        ax.text(ranks[i] + 0.05, y_pos[i], name, va="center", fontsize=9)
    ax.set_yticks([])
    ax.set_xlabel("Average rank (left is better)")
    ax.set_title(f"Critical difference ≈ {cd:.3f}")
    ax.invert_xaxis()
    # naive cliques: group algorithms within CD on 1D axis
    groups = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ranks[j + 1] - ranks[i]) <= cd:
            j += 1
        groups.append((i, j))
        i = j + 1
    for lo, hi in groups:
        if lo == hi:
            continue
        ybar = (y_pos[lo] + y_pos[hi]) / 2.0
        ax.hlines(ybar, ranks[hi], ranks[lo], colors="C0", linewidth=4, alpha=0.6)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def generate_full_statistical_report(
    results_dict: dict[str, list[float]],
    performance_matrix: np.ndarray,
    method_names: list[str],
    output_dir: str,
) -> dict:
    """
    results_dict: algo -> scores across datasets (for Wilcoxon).
    performance_matrix: (n_datasets, n_methods) for Friedman/Nemenyi.
    Saves CSVs and CD plot; returns summary for API.
    """
    import os
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)
    fried = run_friedman_test(performance_matrix)
    wilcox_df = run_wilcoxon_pairwise(results_dict)
    wilcox_df.to_csv(os.path.join(output_dir, "wilcoxon_pairwise.csv"))
    try:
        run_cohens_d_pairwise(results_dict).to_csv(os.path.join(output_dir, "cohens_d_pairwise.csv"))
    except Exception:
        pass
    pd.DataFrame(fried, index=[0]).to_csv(os.path.join(output_dir, "friedman_results.csv"), index=False)
    nem_df = run_nemenyi_test(performance_matrix, method_names=method_names)
    if hasattr(nem_df, "to_csv"):
        nem_df.to_csv(os.path.join(output_dir, "nemenyi_matrix.csv"))

    # mean ranks for CD
    M = np.asarray(performance_matrix, dtype=float)
    ranks = np.argsort(np.argsort(-M, axis=1), axis=1) + 1
    mean_ranks = {method_names[j]: float(np.mean(ranks[:, j])) for j in range(len(method_names))}
    k = M.shape[1]
    N = M.shape[0]
    cd = nemenyi_critical_difference(k, N, alpha=0.05)
    cd_path = os.path.join(output_dir, "cd_diagram.png")
    try:
        plot_critical_difference_diagram(mean_ranks, cd, cd_path)
    except Exception:
        cd_path = ""

    summary = {
        "friedman": fried,
        "cd_diagram_data": mean_ranks,
        "cd_value": cd,
        "cd_plot_path": cd_path,
    }
    with open(os.path.join(output_dir, "statistical_summary.json"), "w") as f:
        import json

        json.dump(summary, f, indent=2, default=str)
    tex_path = os.path.join(output_dir, "statistical_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(
            "\\begin{table}[ht]\n\\centering\n\\caption{Friedman test summary}\n"
            "\\begin{tabular}{lc}\n\\toprule\nMetric & Value \\\\\n\\midrule\n"
        )
        f.write(f"Statistic & {fried.get('statistic', 'NA')} \\\\\n")
        f.write(f"p-value & {fried.get('p_value', 'NA')} \\\\\n")
        f.write(f"Nemenyi critical difference & {cd:.4f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    return summary
