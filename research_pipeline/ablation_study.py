"""
Ablation study: swarm components and the explainability term in the EGSO fitness.

Swarm-component steps (mapped to flags in ``run_one_fold``):

1. GOA-like core (no Levy, no ABC local) — ``LFGOA`` with ``use_levy=False``, ``use_abc_local=False``.
2. GOA + ABC — ``LFGOA``, Levy off, ABC on.
3. LFGOA-ABC — full ``LFGOA``.
4. GFGOA-ABC — ``GFGOA``.
5. LFGFGOA-ABC — ``LFGFGOA``.
6. AGLFGOA-ABC — ``AGLFGOA`` (anti-gravity + Levy + ABC).

Fitness steps, both on the full LFGOA-ABC swarm, isolate the paper's central claim:

7. ``lambda = 0`` — the explainability term is switched off entirely.
8. ``lambda = 0.15`` with uniform weights instead of SHAP attributions — separates
   "a compactness bonus helps" from "SHAP attributions specifically help".

Everything else matches the main campaign (single-objective EGSO fitness, uniform SMOTE)
so the ablation is comparable with the headline table.

Writes ``outputs/ablation/ablation_results.csv`` and ``ablation_table.tex``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from research_pipeline.config import ExperimentConfig, seed_everything
from research_pipeline.data_loader import (
    TARGET,
    clean_dataset,
    load_dataset,
    get_active_feature_names,
    effective_cv_folds,
)
from research_pipeline.main_pipeline import run_one_fold, set_outputs_dir


def _latex_table(df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\caption{Ablation of swarm components and the explainability term (held-out test folds)}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Step & Variant & F1 & MCC & AUC \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        step_tex = str(r["step"]).replace("_", "\\_")
        var_tex = str(r["variant"]).replace("_", "\\_")
        auc = float(r["auc_mean"]) if "auc_mean" in r.index else float("nan")
        lines.append(
            f"{step_tex} & {var_tex} & {float(r['f1_mean']):.4f} & "
            f"{float(r['mcc_mean']):.4f} & {auc:.4f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_ablation(
    *,
    datasets: tuple[str, ...] = ("CM1", "KC1"),
    n_runs: int = 10,
    folds: int = 2,
    base_seed: int = 42,
    n_particles: int = 15,
    max_iter: int = 20,
    out_dir: Path | None = None,
    n_jobs: int = 1,
    imbalance_strategy: str = "smote",
    lambda_interp: float = 0.15,
) -> Path:
    """
    Run all ablation steps and aggregate mean F1 / MCC.

    Args:
        datasets: NASA-style dataset keys.
        n_runs: Independent repeats per step × dataset.
        folds: Stratified CV folds per run.
        base_seed: Global seed offset.
        n_particles: Swarm size.
        max_iter: EGSO iterations.
        out_dir: Output directory (default ``outputs/ablation``).

    Returns:
        Path to ``ablation_results.csv``.
    """
    out_dir = out_dir or (Path(__file__).resolve().parents[1] / "outputs" / "ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    lam = float(lambda_interp)
    # (step label, variant, use_levy, use_abc, lambda, use_shap)
    steps: list[tuple[str, str, bool, bool, float, bool]] = [
        ("S1_GOA_core", "LFGOA", False, False, lam, True),
        ("S2_GOA_ABC", "LFGOA", False, True, lam, True),
        ("S3_LFGOA_ABC", "LFGOA", True, True, lam, True),
        ("S4_GFGOA_ABC", "GFGOA", True, True, lam, True),
        ("S5_LFGFGOA_ABC", "LFGFGOA", True, True, lam, True),
        ("S6_AGLFGOA_ABC", "AGLFGOA", True, True, lam, True),
        ("S7_lambda0_no_interp", "LFGOA", True, True, 0.0, True),
        ("S8_uniform_weights", "LFGOA", True, True, lam, False),
    ]

    rows: list[dict] = []
    for run in range(int(n_runs)):
        rs = int(base_seed) + run
        seed_everything(rs)
        for ds in datasets:
            try:
                X, y = load_dataset(ds)
            except FileNotFoundError as e:
                print("Skip", ds, e, flush=True)
                continue
            feat_cols = list(X.columns) if isinstance(X, pd.DataFrame) else list(get_active_feature_names())
            if isinstance(X, pd.DataFrame):
                df = X.copy()
            else:
                df = pd.DataFrame(np.asarray(X), columns=feat_cols)
            df[TARGET] = np.asarray(y).ravel()
            df = clean_dataset(df)
            feat_cols = [c for c in df.columns if c != TARGET]
            Xn = df[feat_cols].values.astype(float)
            yn = df[TARGET].values.astype(int)
            n_splits = effective_cv_folds(yn, int(folds))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
            for step, variant, ul, ua, lam_step, shap_step in steps:
                f1s, mccs, aucs = [], [], []
                for fold, (tr, te) in enumerate(skf.split(Xn, yn)):
                    res, _, _ = run_one_fold(
                        Xn[tr],
                        yn[tr],
                        Xn[te],
                        yn[te],
                        ds,
                        run_egso=True,
                        run_baselines=False,
                        egso_variant=variant,
                        fold_idx=fold,
                        n_particles_egso=n_particles,
                        max_iter_egso=max_iter,
                        multi_objective=False,
                        imbalance_strategy=str(imbalance_strategy),
                        run_seed=rs,
                        lambda_interp=float(lam_step),
                        use_shap=bool(shap_step),
                        use_levy=ul,
                        use_abc_local=ua if variant == "LFGOA" else True,
                        feature_freq_by_dataset=None,
                        n_jobs=int(n_jobs),
                        pearson_threshold=0.1,
                        collinearity_threshold=0.95,
                        search_cv=3,
                        search_subsample=3000,
                    )
                    key = f"EHSO_{variant}"
                    if key not in res:
                        continue
                    m = res[key]["metrics"]
                    f1s.append(float(m.get("f1", m.get("f1_weighted", 0.0))))
                    mccs.append(float(m.get("mcc", 0.0)))
                    aucs.append(float(m.get("auc_roc", 0.0)))
                if f1s:
                    rows.append(
                        {
                            "step": step,
                            "variant": variant,
                            "dataset": ds,
                            "run": run,
                            "lambda": float(lam_step),
                            "shap_weights": bool(shap_step),
                            "f1_mean": float(np.mean(f1s)),
                            "mcc_mean": float(np.mean(mccs)),
                            "auc_mean": float(np.mean(aucs)),
                        }
                    )

    out_csv = out_dir / "ablation_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    if rows:
        g = (
            pd.DataFrame(rows)
            .groupby(["step", "variant"], as_index=False)[["f1_mean", "mcc_mean", "auc_mean"]]
            .mean()
        )
        g.to_csv(out_dir / "ablation_summary.csv", index=False)
        _latex_table(g, out_dir / "ablation_table.tex")
    return out_csv


def main() -> None:
    """CLI entry for ablation study."""
    p = argparse.ArgumentParser(description="Ablation study (CM1/KC1)")
    p.add_argument("--datasets", nargs="+", default=["CM1", "KC1"])
    p.add_argument("--n-runs", type=int, default=10)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--n-particles", type=int, default=15)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--imbalance-strategy", default="smote")
    p.add_argument("--lambda-interp", type=float, default=0.15)
    p.add_argument(
        "--scratch-dir",
        default=None,
        help="Redirect swarm/training-time scratch artefacts, e.g. when running alongside the main campaign.",
    )
    args = p.parse_args()
    if args.scratch_dir:
        set_outputs_dir(args.scratch_dir)
    cfg = ExperimentConfig(n_runs=args.n_runs, n_folds=args.folds, random_state=args.base_seed)
    print(cfg.to_json(), flush=True)
    path = run_ablation(
        datasets=tuple(str(d) for d in args.datasets),
        n_runs=int(args.n_runs),
        folds=int(args.folds),
        base_seed=int(args.base_seed),
        n_particles=int(args.n_particles),
        max_iter=int(args.max_iter),
        n_jobs=int(args.n_jobs),
        imbalance_strategy=str(args.imbalance_strategy),
        lambda_interp=float(args.lambda_interp),
    )
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    main()
