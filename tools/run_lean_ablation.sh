#!/usr/bin/env bash
# Lean ablation focused on the paper's central claim:
#   S3 full EGSO fitness vs S7 (lambda=0) vs S8 (uniform weights),
# plus the GOA-core and GFGOA component endpoints.
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python3 -W ignore - <<'PY'
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from research_pipeline.config import seed_everything
from research_pipeline.data_loader import (
    TARGET,
    clean_dataset,
    effective_cv_folds,
    get_active_feature_names,
    load_dataset,
)
from research_pipeline.main_pipeline import run_one_fold, set_outputs_dir

set_outputs_dir("outputs_supp")
out_dir = Path("outputs/ablation")
out_dir.mkdir(parents=True, exist_ok=True)

lam = 0.15
steps = [
    ("S1_GOA_core", "LFGOA", False, False, lam, True),
    ("S3_LFGOA_ABC", "LFGOA", True, True, lam, True),
    ("S4_GFGOA_ABC", "GFGOA", True, True, lam, True),
    ("S7_lambda0_no_interp", "LFGOA", True, True, 0.0, True),
    ("S8_uniform_weights", "LFGOA", True, True, lam, False),
]

datasets = ("CM1", "KC1")
n_runs, folds = 1, 3
n_particles, max_iter = 10, 10
n_jobs = 5
rows: list[dict] = []

for run in range(n_runs):
    rs = 42 + run
    seed_everything(rs)
    for ds in datasets:
        X, y = load_dataset(ds)
        feat_cols = list(X.columns) if isinstance(X, pd.DataFrame) else list(get_active_feature_names())
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=feat_cols)
        df[TARGET] = np.asarray(y).ravel()
        df = clean_dataset(df)
        feat_cols = [c for c in df.columns if c != TARGET]
        Xn = df[feat_cols].values.astype(float)
        yn = df[TARGET].values.astype(int)
        skf = StratifiedKFold(n_splits=effective_cv_folds(yn, folds), shuffle=True, random_state=rs)
        for step, variant, ul, ua, lam_step, shap_step in steps:
            f1s, mccs, aucs = [], [], []
            for fold, (tr, te) in enumerate(skf.split(Xn, yn)):
                print(f"[LeanAblation] {step} {ds} run={run} fold={fold}", flush=True)
                res, _, _ = run_one_fold(
                    Xn[tr], yn[tr], Xn[te], yn[te], ds,
                    run_egso=True, run_baselines=False, egso_variant=variant,
                    fold_idx=fold, n_particles_egso=n_particles, max_iter_egso=max_iter,
                    multi_objective=False, imbalance_strategy="smote", run_seed=rs,
                    lambda_interp=float(lam_step), use_shap=bool(shap_step),
                    use_levy=ul, use_abc_local=ua if variant == "LFGOA" else True,
                    n_jobs=n_jobs, pearson_threshold=0.1, collinearity_threshold=0.95,
                    search_cv=3, search_subsample=3000,
                )
                key = f"EHSO_{variant}"
                if key not in res:
                    continue
                m = res[key]["metrics"]
                f1s.append(float(m.get("f1", 0.0)))
                mccs.append(float(m.get("mcc", 0.0)))
                aucs.append(float(m.get("auc_roc", 0.0)))
            if f1s:
                rows.append({
                    "step": step, "variant": variant, "dataset": ds, "run": run,
                    "lambda": float(lam_step), "shap_weights": bool(shap_step),
                    "f1_mean": float(np.mean(f1s)), "mcc_mean": float(np.mean(mccs)),
                    "auc_mean": float(np.mean(aucs)), "n_folds": len(f1s),
                })
                print(f"  -> F1={np.mean(f1s):.3f} MCC={np.mean(mccs):.3f}", flush=True)

raw = pd.DataFrame(rows)
raw.to_csv(out_dir / "ablation_results.csv", index=False)
summary = (
    raw.groupby(["step", "variant"], as_index=False)
    .agg(f1_mean=("f1_mean", "mean"), mcc_mean=("mcc_mean", "mean"), auc_mean=("auc_mean", "mean"))
)
summary.to_csv(out_dir / "ablation_summary.csv", index=False)
print("Wrote", out_dir / "ablation_summary.csv")
print(summary.to_string(index=False))
PY
echo "LEAN_ABLATION_COMPLETE"
