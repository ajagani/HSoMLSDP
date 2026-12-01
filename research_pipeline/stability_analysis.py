"""
Per-algorithm stability on a fixed train/test split (default: CM1, 30 runs).

Computes mean F1, std F1, coefficient of variation (std/mean), and saves a
box-and-whisker plot. CV < 0.05 is treated as ``stable`` in the summary CSV.

Requires the same dependencies as ``main_pipeline`` (optional ``mealpy`` for
PSO/GWO/WOA/SSA/HHO baselines).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# Repo root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research_pipeline import mealpy_swarm
from research_pipeline.data_loader import (
    TARGET,
    clean_dataset,
    effective_cv_folds,
    get_active_feature_names,
    load_dataset,
    suggest_imbalance_strategy,
)
from research_pipeline.main_pipeline import run_one_fold, set_outputs_dir


def _prepare_xy(dataset: str):
    X, y = load_dataset(dataset)
    feat_cols = get_active_feature_names()
    if isinstance(X, pd.DataFrame):
        df = X.copy()
    else:
        df = pd.DataFrame(np.asarray(X), columns=feat_cols)
    df[TARGET] = np.asarray(y).ravel()
    df = clean_dataset(df)
    Xa = df[feat_cols].values.astype(float)
    ya = df[TARGET].values.astype(int)
    return Xa, ya, feat_cols


def _result_f1(results: dict, label: str) -> float | None:
    block = results.get(label)
    if not block or not isinstance(block.get("metrics"), dict):
        return None
    return float(block["metrics"].get("f1", 0.0))


def main() -> None:
    p = argparse.ArgumentParser(description="Stability analysis: repeated runs, F1 stats, boxplot.")
    p.add_argument("--dataset", default="CM1")
    p.add_argument("--n-runs", type=int, default=30, dest="n_runs")
    p.add_argument("--fold", type=int, default=0, help="StratifiedKFold fold index (same split for all runs).")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--n-particles", type=int, default=20)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--multi-objective", action="store_true")
    p.add_argument("--anti-gravity-scale", type=float, default=1.0)
    p.add_argument("--egso-variant", default="LFGOA", help="Variant when running EGSO row.")
    p.add_argument(
        "--imbalance-strategy",
        default="smote",
        help="Match the main campaign; 'auto' reverts to the per-dataset policy.",
    )
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--output-dir", default=None)
    p.add_argument(
        "--scratch-dir",
        default=None,
        help="Redirect swarm/training-time scratch artefacts, e.g. when running alongside the main campaign.",
    )
    args = p.parse_args()
    if args.scratch_dir:
        set_outputs_dir(args.scratch_dir)

    out = args.output_dir or os.path.join(
        os.path.dirname(__file__), "..", "outputs", "stability"
    )
    Path(out).mkdir(parents=True, exist_ok=True)

    X, y, _ = _prepare_xy(str(args.dataset))
    n_splits = effective_cv_folds(y, int(args.folds))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(skf.split(X, y))
    if int(args.fold) < 0 or int(args.fold) >= len(folds):
        raise SystemExit(f"--fold must be in [0, {len(folds) - 1}] for this dataset")
    tr, te = folds[int(args.fold)]
    X_train, X_test = X[tr], X[te]
    y_train, y_test = y[tr], y[te]

    imb = (
        suggest_imbalance_strategy(y_train, str(args.dataset))
        if str(args.imbalance_strategy).lower() == "auto"
        else str(args.imbalance_strategy)
    )
    fw = (0.40, 0.30, 0.20, 0.10)

    specs: list[tuple[str, dict]] = [
        (
            f"EHSO_{args.egso_variant}",
            dict(
                run_egso=True,
                run_baselines=False,
                egso_variant=str(args.egso_variant),
                mealpy_algorithms=None,
            ),
        )
    ]
    if mealpy_swarm.mealpy_available():
        for k in mealpy_swarm.list_mealpy_algorithm_keys():
            specs.append(
                (
                    f"EHSO_Mealpy_{k}",
                    dict(
                        run_egso=False,
                        run_baselines=False,
                        mealpy_algorithms=[k],
                    ),
                )
            )
    else:
        print("Note: mealpy not installed; only EGSO stability row is run.", flush=True)

    summary_rows = []
    series_for_plot: dict[str, list[float]] = {}

    for display_name, kw in specs:
        f1_list: list[float] = []
        for r in range(int(args.n_runs)):
            seed = 10_000 + r
            res, _, _ = run_one_fold(
                X_train,
                y_train,
                X_test,
                y_test,
                str(args.dataset),
                fold_idx=int(args.fold),
                n_particles_egso=int(args.n_particles),
                max_iter_egso=int(args.max_iter),
                multi_objective=bool(args.multi_objective),
                imbalance_strategy=imb,
                run_seed=seed,
                fitness_weights=fw,
                anti_gravity_scale=float(args.anti_gravity_scale),
                n_jobs=int(args.n_jobs),
                pearson_threshold=0.1,
                collinearity_threshold=0.95,
                search_cv=3,
                search_subsample=3000,
                **kw,
            )
            f1 = _result_f1(res, display_name)
            if f1 is not None:
                f1_list.append(f1)
        if not f1_list:
            print(f"Skip {display_name}: no F1 collected", flush=True)
            continue
        arr = np.asarray(f1_list, dtype=float)
        mean_f1 = float(np.mean(arr))
        std_f1 = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        cv = float(std_f1 / mean_f1) if mean_f1 > 1e-12 else float("nan")
        summary_rows.append(
            {
                "algorithm": display_name,
                "n_runs": len(arr),
                "f1_mean": mean_f1,
                "f1_std": std_f1,
                "cv_f1": cv,
                "stable_cv_lt_0.05": bool(cv < 0.05) if np.isfinite(cv) else False,
            }
        )
        series_for_plot[display_name] = f1_list

    df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(out, f"stability_{args.dataset}_fold{args.fold}.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(out, f"stability_{args.dataset}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)

    if series_for_plot:
        plt.figure(figsize=(max(8, 2 * len(series_for_plot)), 5))
        plt.boxplot(
            [series_for_plot[k] for k in series_for_plot],
            labels=list(series_for_plot),
            showmeans=True,
        )
        plt.ylabel("F1 (test)")
        plt.xticks(rotation=35, ha="right")
        plt.title(f"F1 stability — {args.dataset} (n={args.n_runs} runs, fold {args.fold})")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"stability_boxplot_{args.dataset}.png"), dpi=150)
        plt.close()

    print(f"Wrote {csv_path}", flush=True)


if __name__ == "__main__":
    main()
