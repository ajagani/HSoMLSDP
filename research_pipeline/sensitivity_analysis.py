"""
Swarm-budget sensitivity for the EGSO optimizer on one dataset.

Grid over ``n_particles`` x ``max_iter_egso`` (plus ``anti_gravity_scale`` when the
variant uses it); each cell is mean test F1 over ``--repeats`` seeds. This is how the
paper justifies the 20 x 20 budget used in the main campaign.

Writes ``sensitivity_grid_<dataset>.csv`` and a heatmap PNG.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
    return df[feat_cols].values.astype(float), df[TARGET].values.astype(int)


def main() -> None:
    p = argparse.ArgumentParser(description="AGLFGOA parameter sensitivity (grid + heatmap).")
    p.add_argument("--dataset", default="CM1")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument(
        "--n-particles-list",
        type=int,
        nargs="+",
        default=[5, 10, 20, 30],
    )
    p.add_argument(
        "--max-iter-list",
        type=int,
        nargs="+",
        default=[5, 10, 20, 30],
    )
    p.add_argument(
        "--anti-gravity-list",
        type=float,
        nargs="+",
        default=[1.0],
        help="Only meaningful for the AGLFGOA variant; a single value keeps the grid 2-D.",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--multi-objective", action="store_true")
    p.add_argument("--egso-variant", default="LFGOA")
    p.add_argument("--imbalance-strategy", default="smote")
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
        os.path.dirname(__file__), "..", "outputs", "sensitivity"
    )
    Path(out).mkdir(parents=True, exist_ok=True)

    X, y = _prepare_xy(str(args.dataset))
    n_splits = effective_cv_folds(y, int(args.folds))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(skf.split(X, y))
    tr, te = folds[int(args.fold)]
    X_train, X_test = X[tr], X[te]
    y_train, y_test = y[tr], y[te]
    imb = (
        suggest_imbalance_strategy(y_train, str(args.dataset))
        if str(args.imbalance_strategy).lower() == "auto"
        else str(args.imbalance_strategy)
    )
    fw = (0.40, 0.30, 0.20, 0.10)
    variant = str(args.egso_variant)
    result_key = f"EHSO_{variant}"

    rows = []
    base_seed = 50_000
    ag_list = [float(x) for x in args.anti_gravity_list]

    for npart, niter, ag in itertools.product(
        args.n_particles_list,
        args.max_iter_list,
        ag_list,
    ):
        f1s = []
        for rep in range(int(args.repeats)):
            seed = base_seed + rep + 17 * int(npart) + 31 * int(niter) + int(100 * ag)
            res, _, _ = run_one_fold(
                X_train,
                y_train,
                X_test,
                y_test,
                str(args.dataset),
                run_egso=True,
                run_baselines=False,
                egso_variant=variant,
                fold_idx=int(args.fold),
                n_particles_egso=int(npart),
                max_iter_egso=int(niter),
                multi_objective=bool(args.multi_objective),
                imbalance_strategy=imb,
                run_seed=seed,
                fitness_weights=fw,
                mealpy_algorithms=None,
                anti_gravity_scale=float(ag),
                n_jobs=int(args.n_jobs),
                pearson_threshold=0.1,
                collinearity_threshold=0.95,
                search_cv=3,
                search_subsample=3000,
            )
            blk = res.get(result_key)
            if blk and isinstance(blk.get("metrics"), dict):
                f1s.append(float(blk["metrics"].get("f1", 0.0)))
        rows.append(
            {
                "n_particles": int(npart),
                "max_iter": int(niter),
                "anti_gravity_scale": float(ag),
                "f1_mean": float(np.mean(f1s)) if f1s else float("nan"),
                "f1_std": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                "n_ok": len(f1s),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f"sensitivity_grid_{args.dataset}.csv"), index=False)
    with open(os.path.join(out, f"sensitivity_meta_{args.dataset}.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)

    ag_vals = sorted({float(x) for x in df["anti_gravity_scale"].unique()})
    med = float(np.median(ag_vals))
    heat_ag = min(ag_vals, key=lambda t: abs(t - med))
    sub = df[df["anti_gravity_scale"] == heat_ag].copy()
    pivot = sub.pivot_table(
        index="n_particles",
        columns="max_iter",
        values="f1_mean",
        aggfunc="mean",
    )
    plt.figure(figsize=(8, 6))
    im = plt.imshow(pivot.values, aspect="auto", origin="lower", cmap="viridis")
    plt.colorbar(im, label="Mean F1")
    plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
    plt.yticks(range(len(pivot.index)), [str(i) for i in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if np.isfinite(v):
                plt.text(j, i, f"{v:.3f}", ha="center", va="center", color="w", fontsize=8)
    plt.xlabel("Iterations")
    plt.ylabel("Particles")
    title = f"EGSO budget sensitivity (test F1) — {args.dataset}, {variant}"
    plt.title(title if len(ag_list) == 1 else f"{title}, anti_gravity={heat_ag:g}")
    plt.tight_layout()
    plt.savefig(os.path.join(out, f"sensitivity_heatmap_{args.dataset}.png"), dpi=150)
    plt.close()
    print(f"Wrote grid and heatmap under {out}", flush=True)


if __name__ == "__main__":
    main()
