"""
Generate plots: ROC curves, SHAP summary, swarm convergence, training time, feature importance.
Saves under outputs/plots/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _plots_dir(base_dir: str = None) -> str:
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "plots")
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def plot_roc_curves(
    fpr_tpr_per_model: dict,
    save_name: str = "roc_curves.png",
    base_dir: str = None,
):
    """
    fpr_tpr_per_model: {"model_name": (fpr, tpr), ...}.
    """
    dir_ = _plots_dir(base_dir)
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr) in fpr_tpr_per_model.items():
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(dir_, save_name), dpi=150)
    plt.close()


def plot_shap_summary(
    shap_values: np.ndarray,
    feature_names: list,
    save_path: str = None,
    base_dir: str = None,
):
    """
    Bar plot of mean |SHAP| per feature. save_path: optional filename (e.g. shap_summary.png).
    """
    dir_ = _plots_dir(base_dir)
    path = save_path or "shap_summary.png"
    if not os.path.isabs(path):
        path = os.path.join(dir_, path)
    mean_abs = np.abs(shap_values).mean(axis=0)
    names = feature_names or [str(i) for i in range(len(mean_abs))]
    order = np.argsort(mean_abs)[::-1]
    plt.figure(figsize=(8, max(4, len(names) * 0.25)))
    plt.barh([names[i] for i in order], mean_abs[order])
    plt.xlabel("Mean |SHAP value|")
    plt.title("SHAP Summary")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_convergence_curve(
    fitness_per_iteration: list,
    save_name: str = "convergence.png",
    base_dir: str = None,
):
    """
    fitness_per_iteration: list of floats (best fitness at each iteration).
    """
    dir_ = _plots_dir(base_dir)
    plt.figure(figsize=(6, 4))
    plt.plot(fitness_per_iteration, "b-")
    plt.xlabel("Iteration")
    plt.ylabel("Best fitness")
    plt.title("Swarm convergence")
    plt.tight_layout()
    plt.savefig(os.path.join(dir_, save_name), dpi=150)
    plt.close()


def plot_training_time_comparison(
    dataset_name: str,
    model_times: dict,
    save_name: str = None,
    base_dir: str = None,
):
    """
    model_times: {"model_name": seconds, ...}. Bar plot.
    """
    dir_ = _plots_dir(base_dir)
    save_name = save_name or f"training_time_{dataset_name}.png"
    plt.figure(figsize=(8, 4))
    names = list(model_times.keys())
    times = list(model_times.values())
    plt.bar(names, times)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Training time (s)")
    plt.title(f"Training time comparison — {dataset_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(dir_, save_name), dpi=150)
    plt.close()


def plot_feature_importance(
    importance: np.ndarray,
    feature_names: list,
    save_name: str = "feature_importance.png",
    base_dir: str = None,
):
    """
    Bar plot of feature importance (e.g. from SHAP or model).
    """
    dir_ = _plots_dir(base_dir)
    names = feature_names or [str(i) for i in range(len(importance))]
    order = np.argsort(importance)[::-1]
    plt.figure(figsize=(8, max(4, len(names) * 0.25)))
    plt.barh([names[i] for i in order], importance[order])
    plt.xlabel("Importance")
    plt.title("Feature importance")
    plt.tight_layout()
    plt.savefig(os.path.join(dir_, save_name), dpi=150)
    plt.close()
