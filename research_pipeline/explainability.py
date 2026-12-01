"""
Model explainability: SHAP (TreeExplainer), LIME, and feature stability across folds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np


def shap_global_and_values(
    model,
    X: np.ndarray,
    feature_names: list = None,
    max_samples: int = 100,
    *,
    fast: bool = False,
):
    """
    Compute SHAP global importance and values using TreeExplainer.

    Args:
        fast: Use ``feature_perturbation="tree_path_dependent"`` with no background
            dataset. This is the interventional-free variant and is roughly an
            order of magnitude cheaper, which matters inside the EGSO fitness loop.

    Returns (mean_abs_shap per feature, shap_values matrix).
    """
    import shap
    if len(X) > max_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X), max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X
    # Prefer a tree base-estimator when `model` is a stack/ensemble wrapper.
    # This keeps SHAP available inside EGSO fitness (paper requirement).
    base_model = model
    try:
        named = getattr(model, "named_estimators_", None)
        if isinstance(named, dict) and named:
            for key in ("xgb", "rf", "mlp", "dt"):
                if key in named and named[key] is not None:
                    base_model = named[key]
                    break
    except Exception:
        base_model = model

    try:
        if fast:
            explainer = shap.TreeExplainer(base_model, feature_perturbation="tree_path_dependent")
        else:
            explainer = shap.TreeExplainer(base_model, X_sample)
        shap_vals = explainer.shap_values(X_sample, check_additivity=False)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
        shap_vals = np.asarray(shap_vals, dtype=float)
        if shap_vals.ndim == 3:
            # (n_samples, n_features, n_classes) -> positive class
            shap_vals = shap_vals[:, :, -1]
        mean_abs = np.abs(shap_vals).mean(axis=0)
        return mean_abs, shap_vals
    except Exception:
        return None, None


def lime_explain_instance(model, X: np.ndarray, instance_idx: int, feature_names: list, num_features: int = 5):
    """
    Return local LIME feature weights for one instance.
    """
    from lime.lime_tabular import LimeTabularExplainer
    explainer = LimeTabularExplainer(
        X,
        feature_names=feature_names or [str(i) for i in range(X.shape[1])],
        class_names=["Non-Defective", "Defective"],
        mode="classification",
    )
    exp = explainer.explain_instance(
        X[instance_idx],
        model.predict_proba,
        num_features=num_features,
    )
    return {k: float(v) for k, v in exp.as_list()}


def generate_global_shap_to_disk(
    model,
    X_test: np.ndarray,
    feature_names: list[str],
    output_dir: str,
    dataset_tag: str,
    model_tag: str,
    *,
    max_samples: int = 200,
    dpi: int = 300,
) -> str | None:
    """
    Compute mean |SHAP| for tree-compatible models, save CSV + summary PNG.
    Returns path to CSV or None on failure.
    """
    import os

    mean_abs, shap_vals = shap_global_and_values(model, X_test, feature_names, max_samples=max_samples)
    if mean_abs is None:
        return None
    os.makedirs(output_dir, exist_ok=True)
    safe_ds = (dataset_tag or "NA").replace("/", "_")
    safe_m = (model_tag or "model").replace("/", "_")
    csv_path = os.path.join(output_dir, f"global_shap_{safe_ds}_{safe_m}.csv")
    with open(csv_path, "w") as f:
        f.write("feature,mean_abs_shap\n")
        names = feature_names or [str(i) for i in range(len(mean_abs))]
        for nm, v in zip(names, np.asarray(mean_abs).ravel()):
            f.write(f"{nm},{float(v)}\n")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        order = np.argsort(-np.abs(mean_abs))[:20]
        plt.figure(figsize=(8, 5), dpi=dpi)
        plt.barh([names[i] for i in order[::-1]], [float(mean_abs[i]) for i in order[::-1]])
        plt.xlabel("Mean |SHAP|")
        plt.title(f"Global SHAP — {safe_ds} / {safe_m}")
        plt.tight_layout()
        png_path = os.path.join(output_dir, f"shap_summary_{safe_ds}_{safe_m}.png")
        plt.savefig(png_path)
        plt.close()
    except Exception:
        pass
    return csv_path


def generate_local_shap_dict(
    model,
    X_single: np.ndarray,
    feature_names: list[str] | None,
) -> dict[str, float]:
    """SHAP values for one row (tree explainer); returns {feature: shap_value}."""
    mean_abs, shap_vals = shap_global_and_values(model, X_single, feature_names, max_samples=len(X_single))
    if shap_vals is None or mean_abs is None:
        return {}
    row = np.asarray(shap_vals)[0]
    names = feature_names or [str(i) for i in range(len(row))]
    return {names[i]: float(row[i]) for i in range(len(row))}


def generate_shap_plots(
    model: Any,
    X: np.ndarray,
    feature_names: List[str],
    dataset: str,
    *,
    out_root: str | Path = "outputs/shap",
    max_samples: int = 200,
    dpi: int = 200,
) -> dict[str, str]:
    """
    Save global SHAP beeswarm, mean-|SHAP| bar chart, and CSV for one dataset.

    Uses ``TreeExplainer`` when a tree base learner is available; otherwise
    ``shap.KernelExplainer`` on a small background (slow but publication-safe).

    Args:
        model: Fitted classifier (stacking or tree).
        X: Feature matrix (same space the model expects).
        feature_names: One name per column of ``X``.
        dataset: Short dataset tag used in output paths.
        out_root: Root directory; files go under ``{out_root}/{dataset}/``.
        max_samples: Row cap for SHAP and plots.
        dpi: Figure resolution.

    Returns:
        Map with keys ``summary_png``, ``bar_png``, ``csv`` -> absolute or relative paths.
    """
    import csv

    X = np.asarray(X, dtype=float)
    names = list(feature_names) if feature_names else [str(i) for i in range(X.shape[1])]
    root = Path(out_root) / str(dataset).replace("/", "_")
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "global_shap_values.csv"
    summary_png = root / "global_summary.png"
    bar_png = root / "global_bar.png"

    n = min(int(max_samples), len(X))
    Xs = X[:n] if len(X) > n else X

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    base_model = model
    try:
        named = getattr(model, "named_estimators_", None)
        if isinstance(named, dict) and named:
            for key in ("xgb", "rf", "mlp", "dt"):
                if key in named and named[key] is not None:
                    base_model = named[key]
                    break
    except Exception:
        base_model = model

    shap_vals: Optional[np.ndarray] = None
    try:
        ex = shap.TreeExplainer(base_model, Xs)
        sv = ex.shap_values(Xs)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        shap_vals = np.asarray(sv, dtype=float)
    except Exception:
        try:
            bg = Xs[: min(50, len(Xs))]

            def _positive_class_proba(z: np.ndarray) -> np.ndarray:
                p = model.predict_proba(np.asarray(z, dtype=float))
                p = np.asarray(p, dtype=float)
                if p.ndim == 1:
                    return p
                if p.shape[1] == 1:
                    return p[:, 0]
                return p[:, 1]

            exk = shap.KernelExplainer(_positive_class_proba, bg)
            shap_vals = np.asarray(exk.shap_values(Xs, nsamples=min(200, 50 * Xs.shape[1])), dtype=float)
        except Exception:
            shap_vals = None

    if shap_vals is None or shap_vals.size == 0:
        return {}

    mean_abs = np.abs(shap_vals).mean(axis=0).ravel()
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["feature", "mean_abs_shap"])
        for nm, v in zip(names, mean_abs):
            w.writerow([nm, float(v)])

    order = np.argsort(-mean_abs)[: min(20, len(mean_abs))]
    plt.figure(figsize=(8, 5), dpi=dpi)
    plt.barh([names[i] for i in order[::-1]], [float(mean_abs[i]) for i in order[::-1]], color="steelblue")
    plt.xlabel("Mean |SHAP|")
    plt.title(f"Global SHAP (bar) — {dataset}")
    plt.tight_layout()
    plt.savefig(bar_png)
    plt.close()

    try:
        shap.summary_plot(
            shap_vals,
            Xs,
            feature_names=names,
            show=False,
            plot_type="dot",
            max_display=min(20, Xs.shape[1]),
        )
        plt.title(f"Global SHAP — {dataset}")
        plt.tight_layout()
        plt.savefig(summary_png)
        plt.close()
    except Exception:
        plt.figure(figsize=(8, 5), dpi=dpi)
        plt.imshow(np.abs(shap_vals).T, aspect="auto", cmap="viridis")
        plt.colorbar(label="|SHAP|")
        plt.xlabel("Sample")
        plt.ylabel("Feature index")
        plt.title(f"Global SHAP (heatmap) — {dataset}")
        plt.tight_layout()
        plt.savefig(summary_png)
        plt.close()

    return {
        "csv": str(csv_path),
        "bar_png": str(bar_png),
        "summary_png": str(summary_png),
    }


def feature_stability_spearman(per_fold_importance: list) -> np.ndarray:
    """
    per_fold_importance: list of arrays, each shape (n_features,).
    Returns Spearman correlation of each feature's importance across folds.
    """
    from scipy.stats import spearmanr
    arr = np.array(per_fold_importance)
    n_f = arr.shape[1]
    stability = np.zeros(n_f)
    for i in range(n_f):
        # Correlation of feature i across folds (fold index as second variable)
        if arr[:, i].std() > 0:
            r, _ = spearmanr(np.arange(len(per_fold_importance)), arr[:, i])
            stability[i] = r if not np.isnan(r) else 0
        else:
            stability[i] = 0
    return stability
