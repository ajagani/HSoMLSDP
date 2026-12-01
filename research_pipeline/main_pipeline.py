"""
Main EHSOEnsemble + EGSO research pipeline.

Flow: load datasets -> clean -> (optional CodeBERT) -> K-fold CV ->
per-fold scale + SMOTETomek -> EGSO or baselines -> evaluate ->
statistical tests -> plots -> save to outputs/.
"""

import os
import sys
import json
import argparse
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# Reduce noisy warnings from sklearn/LightGBM (feature names, convergence)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", message=".*feature names.*")
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

# Ensure package is importable when run from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research_pipeline.data_loader import (
    load_dataset,
    clean_dataset,
    get_fold_data,
    FEATURE_NAMES,
    TARGET,
    get_active_feature_names,
    suggest_imbalance_strategy,
    effective_cv_folds,
)
from research_pipeline.ensemble_model import train_stacking_ensemble, predict_ensemble, predict_proba_ensemble
from research_pipeline.egso_optimizer import LFGOA_ABC, GFGOA_ABC
from research_pipeline.explainability import shap_global_and_values
from research_pipeline.evaluation import compute_metrics, extract_proba
from research_pipeline.baselines import train_baseline, train_lfgoa_abc_xgb, train_gfgoa_abc_xgb, train_standalone_abc, train_standalone_goa
from research_pipeline.statistical_tests import (
    friedman_test,
    nemenyi_posthoc,
    generate_full_statistical_report,
)
from research_pipeline import mealpy_swarm
from research_pipeline.training_time_logger import log_training_time, get_log_path
from research_pipeline.visualization import (
    plot_roc_curves,
    plot_training_time_comparison,
    plot_feature_importance,
)

N_FOLDS = 10
OUTPUTS_DIR = None


def _out(subdir: str):
    global OUTPUTS_DIR
    if OUTPUTS_DIR is None:
        OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
    d = os.path.join(OUTPUTS_DIR, subdir)
    os.makedirs(d, exist_ok=True)
    return d


def set_outputs_dir(path: str) -> str:
    """
    Redirect the per-fold scratch artefacts (swarm traces, training-time log, plots).

    The supplementary studies call this so they can run concurrently with the main
    campaign without overwriting its swarm logs, which are keyed only by dataset and fold.
    """
    global OUTPUTS_DIR
    OUTPUTS_DIR = os.path.abspath(path)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    return OUTPUTS_DIR


def plot_swarm_traces(swarm_log_dir: str, plots_dir: str) -> None:
    """
    Average the per-fold convergence and diversity traces into one figure per algorithm.

    Each swarm run writes ``convergence_<algo>_<dataset>_fold<k>.csv`` and the matching
    diversity trace; the paper needs one curve per algorithm, so traces are padded to a
    common length with their final value and averaged across folds and datasets.
    """
    import glob
    import re

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.isdir(swarm_log_dir):
        return
    for kind, ylabel in (("convergence", "Best fitness"), ("diversity", "Mean pairwise distance")):
        series: dict[str, list[np.ndarray]] = {}
        for path in sorted(glob.glob(os.path.join(swarm_log_dir, f"{kind}_*.csv"))):
            m = re.match(rf"{kind}_(.+)_(\w+)_fold\d+\.csv", os.path.basename(path))
            if not m:
                continue
            try:
                vals = pd.read_csv(path).iloc[:, 1].to_numpy(dtype=float)
            except Exception:
                continue
            if len(vals):
                series.setdefault(m.group(1), []).append(vals)
        if not series:
            continue
        plt.figure(figsize=(6, 4))
        for algo, runs in sorted(series.items()):
            width = max(len(r) for r in runs)
            padded = np.array([np.pad(r, (0, width - len(r)), mode="edge") for r in runs])
            plt.plot(np.arange(width), padded.mean(axis=0), label=f"{algo} (n={len(runs)})")
        plt.xlabel("Iteration")
        plt.ylabel(ylabel)
        plt.title(f"Swarm {kind} (mean over folds and datasets)")
        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        os.makedirs(plots_dir, exist_ok=True)
        plt.savefig(os.path.join(plots_dir, f"swarm_{kind}.png"), dpi=300)
        plt.close()


def _plot_fold_figures(results: dict, y_true: np.ndarray, dataset_name: str, egso_variant: str) -> None:
    """
    Write the per-dataset ROC overlay and the EGSO SHAP/importance bars for one fold.

    Called on the first fold only: the figures illustrate model behaviour and would
    otherwise be overwritten once per fold for no extra information.
    """
    from sklearn.metrics import roc_curve

    try:
        curves: dict[str, tuple] = {}
        for name, data in results.items():
            prob = extract_proba(data.get("y_proba"))
            if prob is None or len(prob) != len(y_true) or len(np.unique(y_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true, prob)
            curves[name] = (fpr, tpr)
        if len(curves) >= 2:
            plot_roc_curves(curves, save_name=f"roc_{dataset_name}.png", base_dir=_out("plots"))
    except Exception as ex:
        print(f"  ROC plot skipped for {dataset_name}: {ex}", flush=True)

    egso = results.get(f"EHSO_{egso_variant}")
    if not egso or egso.get("model") is None or egso.get("mask") is None:
        return
    try:
        idx = np.where(np.asarray(egso["mask"]).ravel() > 0)[0]
        names = [f"f{i}" for i in idx]
        active = get_active_feature_names()
        if len(active) > int(idx.max(initial=0)):
            names = [str(active[i]) for i in idx]
        # SHAP needs the same feature space the model was fitted on; y_proba's
        # companion matrix is not kept, so fall back to model importances when absent.
        model = egso["model"]
        importance = None
        named = getattr(model, "named_estimators_", {}) or {}
        for key in ("xgb", "rf", "dt"):
            est = named.get(key)
            if est is not None and hasattr(est, "feature_importances_"):
                importance = np.asarray(est.feature_importances_, dtype=float)
                break
        if importance is not None and len(importance) == len(names):
            plot_feature_importance(
                importance,
                names,
                save_name=f"feature_importance_{dataset_name}.png",
                base_dir=_out("plots"),
            )
    except Exception as ex:
        print(f"  Feature-importance plot skipped for {dataset_name}: {ex}", flush=True)


def run_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str,
    run_egso: bool = True,
    run_baselines: bool = True,
    egso_variant: str = "LFGOA",
    use_ensemble: bool = True,
    *,
    fold_idx: int = 0,
    n_particles_egso: int = 5,
    max_iter_egso: int = 8,
    multi_objective: bool = False,
    imbalance_strategy: str = "smotetomek",
    run_seed: int = 42,
    test_size: float = 0.25,
    pearson_threshold: float | None = 0.1,
    collinearity_threshold: float | None = 0.95,
    n_jobs: int = 1,
    search_subsample: int | None = None,
    search_cv: int = 3,
    fitness_weights: tuple[float, float, float, float] = (0.40, 0.30, 0.20, 0.10),
    egso_weights: tuple[float, float, float] = (0.40, 0.30, 0.30),
    lambda_interp: float = 0.15,
    use_shap: bool = True,
    use_levy: bool = True,
    use_abc_local: bool = True,
    feature_freq_by_dataset: dict | None = None,
    mealpy_algorithms: list[str] | None = None,
    anti_gravity_scale: float = 1.0,
):
    """
    For one fold: scale + SMOTETomek on train, train EGSO and/or baselines, evaluate on test.
    Returns dict of model_name -> {"metrics": {...}, "y_pred", "y_proba", "model", "mask"}.
    """
    print(f"[Fold] dataset={dataset_name} train={len(X_train)} test={len(X_test)}")

    # ── Inner split for EGSO validation (MUST happen before SMOTE/scaling) ──
    from sklearn.model_selection import train_test_split

    X_train_inner, X_val_inner, y_train_inner, y_val_inner = train_test_split(
        X_train,
        y_train,
        test_size=test_size,
        random_state=int(run_seed),
        stratify=y_train,
    )
    print(f"[InnerSplit] train_inner={len(X_train_inner)} val_inner={len(X_val_inner)}")

    # Apply scaler + SMOTE-Tomek ONLY on train_inner; val_inner/test stay untouched (scaled only)
    X_tr_inner_bal, y_tr_inner_bal, X_val_s, y_val_s, scaler_inner, pearson_mask = get_fold_data(
        X_train_inner,
        y_train_inner,
        X_val_inner,
        y_val_inner,
        scale_fit_on_train=True,
        random_state=int(run_seed),
        scaler_kind="standard",
        apply_iqr_outlier_removal=True,
        imbalance_strategy=imbalance_strategy,
        dataset_key=dataset_name,
        pearson_threshold=pearson_threshold,
        collinearity_threshold=collinearity_threshold,
    )
    scaler_out = scaler_inner
    print(f"[SMOTE] train_inner_bal={len(X_tr_inner_bal)} val_inner={len(X_val_s)}")

    # Test fold: scale using train_inner scaler ONLY (never fit on test)
    X_te_s = scaler_inner.transform(X_test)
    if pearson_mask is not None:
        X_te_s = X_te_s[:, pearson_mask]
    y_te = y_test

    n_features = X_tr_inner_bal.shape[1]
    n_features_original = int(X_train.shape[1])
    results = {}

    def _accumulate_selection(mask: np.ndarray | None) -> None:
        """
        Count feature selections in the *original* column space.

        The relevance/collinearity filters are refit per fold, so the swarm's mask
        is indexed against a fold-specific subset. Mapping back keeps the frequency
        table comparable across folds.
        """
        if feature_freq_by_dataset is None or mask is None:
            return
        selected = np.zeros(n_features_original, dtype=np.int64)
        local = np.asarray(mask, dtype=np.int64).ravel()
        if pearson_mask is not None:
            kept = np.where(pearson_mask)[0]
            selected[kept[: len(local)]] = local[: len(kept)]
        else:
            selected[: len(local)] = local[:n_features_original]
        acc = feature_freq_by_dataset.setdefault(
            dataset_name, np.zeros(n_features_original, dtype=np.int64)
        )
        acc += selected

    def _threshold_from_validation(val_prob: np.ndarray) -> float:
        """F1-optimal threshold on the inner validation split (never the test fold)."""
        from sklearn.metrics import precision_recall_curve

        prec, rec, thr = precision_recall_curve(y_val_s, val_prob)
        f1v = (2 * prec * rec) / (prec + rec + 1e-12)
        return float(thr[int(np.argmax(f1v[:-1]))]) if len(thr) > 0 else 0.5

    def _finalize_ehso_stack(best_pos: np.ndarray, mask: np.ndarray, conv_iter: int, result_label: str) -> None:
        """
        Refit the winning particle as an OOF stack and score the held-out test fold.

        Training uses exactly the partition every baseline sees (inner training split,
        scaled and resampled), so the comparison isolates the optimizer rather than the
        amount of data. The decision threshold comes from the inner validation split,
        which the model never trains on.
        """
        from research_pipeline.egso_optimizer import decode_particle

        params, _mask_chk = decode_particle(best_pos, n_features=n_features, random_state=int(run_seed))
        idx = np.where(mask > 0)[0]

        base_params = {"rf": params["rf"], "xgb": params["xgb"], "dt": params["dt"]}
        model, _ = train_stacking_ensemble(
            X_tr_inner_bal[:, idx],
            y_tr_inner_bal,
            cv=5,
            random_state=int(run_seed),
            base_params=base_params,
        )

        val_prob = extract_proba(predict_proba_ensemble(model, X_val_s[:, idx]))
        if val_prob is None:
            return
        best_thr = _threshold_from_validation(val_prob)

        y_proba = predict_proba_ensemble(model, X_te_s[:, idx])
        y_prob = extract_proba(y_proba)
        if y_prob is None:
            return
        y_pred = (y_prob >= best_thr).astype(int)

        metrics = compute_metrics(y_te, y_pred, y_prob)
        metrics["best_threshold"] = best_thr
        metrics["convergence_iteration"] = int(conv_iter)
        metrics["n_selected_features"] = int(len(idx))
        results[result_label] = {
            "metrics": metrics,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "model": model,
            "mask": mask,
            "scaler": scaler_inner,
        }

    def _finalize_single_xgb(best_pos: np.ndarray, mask: np.ndarray, conv_iter: int, result_label: str) -> None:
        """Ablation: train a single XGBoost model (no ensemble) with decoded params + mask."""
        from research_pipeline.egso_optimizer import decode_particle
        from xgboost import XGBClassifier

        params, _ = decode_particle(best_pos, n_features=n_features, random_state=int(run_seed))
        idx = np.where(mask > 0)[0]

        model = XGBClassifier(
            random_state=int(run_seed),
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
            **params["xgb"],
        )
        model.fit(X_tr_inner_bal[:, idx], y_tr_inner_bal)

        val_prob = extract_proba(model.predict_proba(X_val_s[:, idx]))
        if val_prob is None:
            return
        best_thr = _threshold_from_validation(val_prob)

        y_proba = model.predict_proba(X_te_s[:, idx])
        y_prob = extract_proba(y_proba)
        if y_prob is None:
            return
        y_pred = (y_prob >= best_thr).astype(int)
        metrics = compute_metrics(y_te, y_pred, y_prob)
        metrics["best_threshold"] = best_thr
        metrics["convergence_iteration"] = int(conv_iter)
        metrics["n_selected_features"] = int(len(idx))
        results[result_label] = {
            "metrics": metrics,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "model": model,
            "mask": mask,
            "scaler": scaler_inner,
        }

    if run_egso:
        import time
        from research_pipeline.algorithms import AGLFGOA_ABC, AGFGOA_ABC, LFGFGOA_ABC

        t0 = time.perf_counter()
        log_swarm = os.path.join(_out("logs"), "swarm")
        os.makedirs(log_swarm, exist_ok=True)
        v = str(egso_variant).upper().replace("-", "_")
        common_kw = dict(
            n_particles=int(n_particles_egso),
            n_features=n_features,
            max_iter=int(max_iter_egso),
            random_state=int(run_seed),
            log_dir=log_swarm,
            dataset_name=dataset_name,
            fold_idx=int(fold_idx),
            multi_objective=bool(multi_objective),
            fitness_weights=tuple(float(x) for x in fitness_weights),
            egso_weights=tuple(float(x) for x in egso_weights),
            use_shap=bool(use_shap),
            n_jobs=int(n_jobs),
            search_cv=int(search_cv),
            search_subsample=search_subsample,
        )
        if v in ("AGLFGOA", "AGLFGOA_ABC"):
            opt = AGLFGOA_ABC(**common_kw, anti_gravity_scale=float(anti_gravity_scale))
        elif v in ("AGFGOA", "AGFGOA_ABC"):
            opt = AGFGOA_ABC(**common_kw)
        elif v in ("LFGFGOA", "LFGFGOA_ABC", "LFGFGOAABC"):
            opt = LFGFGOA_ABC(**common_kw)
        elif v == "GFGOA":
            opt = GFGOA_ABC(
                w_max=0.9,
                w_min=0.4,
                use_sinusoidal_c=False,
                use_abc=bool(use_abc_local),
                **common_kw,
            )
        else:
            opt = LFGOA_ABC(
                w_max=0.9,
                w_min=0.4,
                use_sinusoidal_c=False,
                use_levy=bool(use_levy),
                use_abc=bool(use_abc_local),
                **common_kw,
            )
        # EGSO optimization uses train_inner (SMOTEd) + val_inner (never SMOTEd)
        best_pos, _best_fit, _model_inner, mask, conv_iter = opt.optimize(
            X_tr_inner_bal,
            y_tr_inner_bal,
            X_val_s,
            y_val_s,
            lambda_interp=float(lambda_interp),
            xgb_only=not bool(use_ensemble),
        )
        elapsed = time.perf_counter() - t0
        log_training_time(dataset_name, f"EHSO_{egso_variant}", round(elapsed, 4), base_dir=_out("logs"))
        _accumulate_selection(mask)
        if mask is not None:
            if bool(use_ensemble):
                _finalize_ehso_stack(best_pos, mask, int(conv_iter), f"EHSO_{egso_variant}")
            else:
                _finalize_single_xgb(best_pos, mask, int(conv_iter), f"EHSO_{egso_variant}_NoEnsemble")

    if mealpy_algorithms:
        for ma in mealpy_algorithms:
            try:
                import time
                from research_pipeline.mealpy_swarm import mealpy_available, run_mealpy_on_fitness

                if not mealpy_available():
                    print("  Mealpy baselines skipped (pip install mealpy).", flush=True)
                    break
                t0 = time.perf_counter()
                bp, msk, _bf, ci = run_mealpy_on_fitness(
                    str(ma),
                    X_tr_inner_bal,
                    y_tr_inner_bal,
                    X_val_s,
                    y_val_s,
                    n_features,
                    epoch=int(max_iter_egso),
                    pop_size=int(n_particles_egso),
                    seed=int(run_seed),
                    multi_objective=bool(multi_objective),
                    fitness_weights=tuple(float(x) for x in fitness_weights),
                    xgb_only=False,
                )
                elapsed = time.perf_counter() - t0
                log_training_time(dataset_name, f"EHSO_Mealpy_{ma}", round(elapsed, 4), base_dir=_out("logs"))
                _accumulate_selection(msk)
                if msk is not None:
                    _finalize_ehso_stack(bp, msk, int(ci), f"EHSO_Mealpy_{ma}")
            except Exception as e:
                print(f"  Mealpy {ma} failed: {e}", flush=True)

    if run_baselines:
        baseline_names = ["SVM", "RandomForest", "XGBoost", "LightGBM", "CatBoost", "DNN"]
        for name in baseline_names:
            try:
                import time
                t0 = time.perf_counter()
                model, y_pred, y_proba = train_baseline(name, X_tr_inner_bal, y_tr_inner_bal, X_te_s, y_te)
                elapsed = time.perf_counter() - t0
                log_training_time(dataset_name, name, round(elapsed, 4), base_dir=_out("logs"))
                # If proba available, do threshold optimization on val_inner and apply to test
                if y_proba is not None:
                    from sklearn.metrics import precision_recall_curve

                    try:
                        val_prob = extract_proba(model.predict_proba(X_val_s))
                        if val_prob is None:
                            raise ValueError("no proba")
                        prec, rec, thr = precision_recall_curve(y_val_s, val_prob)
                        f1 = (2 * prec * rec) / (prec + rec + 1e-12)
                        best_thr = float(thr[int(np.argmax(f1[:-1]))]) if len(thr) > 0 else 0.5
                        test_prob = extract_proba(model.predict_proba(X_te_s))
                        if test_prob is None:
                            raise ValueError("no proba")
                        y_pred = (test_prob >= best_thr).astype(int)
                        metrics = compute_metrics(y_te, y_pred, test_prob)
                        metrics["best_threshold"] = best_thr
                    except Exception:
                        metrics = compute_metrics(y_te, y_pred, y_proba)
                else:
                    metrics = compute_metrics(y_te, y_pred, y_proba)
                results[name] = {"metrics": metrics, "y_pred": y_pred, "y_proba": y_proba, "model": model, "mask": None}
            except Exception as e:
                print(f"  Baseline {name} failed: {e}")
        for label, fn in [
            ("HSoMLSDP_LFGOA_ABC_XGB", train_lfgoa_abc_xgb), 
            ("HSoMLSDP_GFGOA_ABC_XGB", train_gfgoa_abc_xgb),
            ("Standalone_ABC_XGB", train_standalone_abc),
            ("Standalone_GOA_XGB", train_standalone_goa),
        ]:
            try:
                import time
                t0 = time.perf_counter()
                # Fitness validation MUST be val_inner, never the outer test fold.
                # (An earlier bug passed X_te_s/y_te here and contaminated HSoMLSDP/Standalone numbers.)
                model, mask, y_pred, y_proba = fn(
                    X_tr_inner_bal,
                    y_tr_inner_bal,
                    X_val_s,
                    y_val_s,
                    n_features,
                    max_iter=5,
                )
                elapsed = time.perf_counter() - t0
                log_training_time(dataset_name, label, round(elapsed, 4), base_dir=_out("logs"))
                if mask is not None:
                    idx = np.where(mask > 0)[0]
                    X_te_sub = X_te_s[:, idx]
                    # threshold optimization using val_inner when possible
                    if hasattr(model, "predict_proba"):
                        from sklearn.metrics import precision_recall_curve

                        try:
                            val_prob = extract_proba(model.predict_proba(X_val_s[:, idx]))
                            if val_prob is None:
                                raise ValueError("no proba")
                            prec, rec, thr = precision_recall_curve(y_val_s, val_prob)
                            f1 = (2 * prec * rec) / (prec + rec + 1e-12)
                            best_thr = float(thr[int(np.argmax(f1[:-1]))]) if len(thr) > 0 else 0.5
                            test_prob = extract_proba(model.predict_proba(X_te_sub))
                            if test_prob is None:
                                raise ValueError("no proba")
                            y_pred = (test_prob >= best_thr).astype(int)
                            y_proba = test_prob
                            metrics = compute_metrics(y_te, y_pred, y_proba)
                            metrics["best_threshold"] = best_thr
                        except Exception:
                            y_pred = model.predict(X_te_sub)
                            y_proba = extract_proba(model.predict_proba(X_te_sub))
                            metrics = compute_metrics(y_te, y_pred, y_proba)
                    else:
                        y_pred = model.predict(X_te_sub)
                        metrics = compute_metrics(y_te, y_pred, None)
                else:
                    metrics = compute_metrics(y_te, y_pred, y_proba)
                results[label] = {"metrics": metrics, "y_pred": y_pred, "y_proba": y_proba, "model": model, "mask": mask}
            except Exception as e:
                print(f"  {label} failed: {e}")

    if fold_idx == 0:
        _plot_fold_figures(results, y_te, dataset_name, egso_variant)

    last_egso = results.get(f"EHSO_{egso_variant}")
    egso_artifacts = None
    if last_egso and last_egso.get("model") is not None:
        _thr = last_egso.get("metrics", {}).get("best_threshold")
        egso_artifacts = (last_egso["model"], last_egso["mask"], last_egso["scaler"], _thr)
    return results, scaler_out, egso_artifacts


def run_calibration(args, egso_weights: tuple[float, float, float]) -> None:
    """
    Time a small batch of fitness evaluations per dataset and project the campaign runtime.

    Uses the same preprocessing path as a real fold, so the per-evaluation cost
    reflects the actual feature count and training-set size after filtering,
    subsampling and resampling.
    """
    import time

    from sklearn.model_selection import train_test_split

    from research_pipeline.egso_optimizer import time_fitness_evaluations

    n_evals_probe = 20
    per_run_evals = int(args.n_particles) * int(args.max_iter_egso)
    total_seconds = 0.0
    print("\n=== EGSO calibration ===", flush=True)
    print(
        f"grid: {len(args.datasets)} datasets x {args.folds} folds x {args.n_runs} runs "
        f"x {per_run_evals} evaluations/run",
        flush=True,
    )
    for dname in args.datasets:
        try:
            X, y = load_dataset(dname)
        except FileNotFoundError as e:
            print(f"Skip {dname}: {e}", flush=True)
            continue
        feat_cols = get_active_feature_names()
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=feat_cols)
        df[TARGET] = np.asarray(y).ravel()
        df = clean_dataset(df)
        Xa = df[feat_cols].values.astype(float)
        ya = df[TARGET].values.astype(int)

        X_tr, X_te, y_tr, y_te = train_test_split(
            Xa, ya, test_size=1.0 / max(2, int(args.folds)), random_state=int(args.base_seed), stratify=ya
        )
        X_ti, X_vi, y_ti, y_vi = train_test_split(
            X_tr, y_tr, test_size=float(args.test_size), random_state=int(args.base_seed), stratify=y_tr
        )
        X_bal, y_bal, X_val_s, y_val_s, _sc, _mask = get_fold_data(
            X_ti,
            y_ti,
            X_vi,
            y_vi,
            scale_fit_on_train=True,
            random_state=int(args.base_seed),
            scaler_kind="standard",
            apply_iqr_outlier_removal=True,
            imbalance_strategy=str(args.imbalance_strategy),
            dataset_key=str(dname),
            pearson_threshold=args.pearson_threshold if args.pearson_threshold > 0 else None,
            collinearity_threshold=args.collinearity_threshold if args.collinearity_threshold > 0 else None,
        )
        t0 = time.perf_counter()
        per_eval = time_fitness_evaluations(
            X_bal,
            y_bal,
            X_val_s,
            y_val_s,
            int(X_bal.shape[1]),
            n_evals=n_evals_probe,
            n_jobs=int(args.n_jobs),
            random_state=int(args.base_seed),
            search_cv=int(args.search_cv),
            search_subsample=int(args.search_subsample) or None,
            use_shap=not bool(args.no_shap),
        )
        probe_wall = time.perf_counter() - t0
        ds_seconds = per_eval * per_run_evals * int(args.folds) * int(args.n_runs)
        total_seconds += ds_seconds
        print(
            f"  {dname:<5} rows={len(X_bal):<6} feats={X_bal.shape[1]:<3} "
            f"{per_eval:6.3f} s/eval (probe {probe_wall:5.1f} s) -> {ds_seconds / 3600.0:6.2f} h",
            flush=True,
        )
    print(f"\nProjected EGSO wall clock for this grid: {total_seconds / 3600.0:.1f} h", flush=True)
    print("(baselines and final refits add roughly 5-10% on top)\n", flush=True)


def main() -> None:
    from pathlib import Path

    from research_pipeline.config import ExperimentConfig, seed_everything

    parser = argparse.ArgumentParser(description="EHSOEnsemble + EGSO research pipeline")
    parser.add_argument("--datasets", nargs="+", default=["CM1"], help="Dataset names (e.g. CM1 KC1)")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--n-runs", type=int, default=1, help="Independent pipeline repeats (seeds base_seed+run).")
    parser.add_argument("--base-seed", type=int, default=42, help="Base RNG seed (each run adds run index).")
    parser.add_argument("--no-egso", action="store_true", help="Skip EGSO, run only baselines")
    parser.add_argument("--no-baselines", action="store_true", help="Skip baselines, run only EGSO")
    parser.add_argument(
        "--egso-variant",
        choices=["LFGOA", "GFGOA", "AGLFGOA", "AGFGOA", "LFGFGOA"],
        default="LFGOA",
        help="Swarm variant: classic LFGOA/GFGOA or anti-gravity / triple-hybrid extensions.",
    )
    parser.add_argument("--n-particles", type=int, default=5, help="EGSO swarm size (use 100 for paper-grade).")
    parser.add_argument("--max-iter-egso", type=int, default=8, help="EGSO outer iterations (use 100 for paper-grade).")
    parser.add_argument("--multi-objective", action="store_true", help="Use F1/MCC/FPR/feature multi-objective fitness.")
    parser.add_argument(
        "--fitness-weights",
        type=str,
        default="0.4,0.3,0.2,0.1",
        help="Comma-separated w1..w4 for multi-objective fitness (F1, MCC, 1-FPR, feature ratio).",
    )
    parser.add_argument(
        "--disable-levy",
        action="store_true",
        help="LFGOA only: disable Levy perturbations (ablation / GOA-like).",
    )
    parser.add_argument(
        "--disable-abc-local",
        action="store_true",
        help="LFGOA/GFGOA: disable ABC-style single-dimension local tweak.",
    )
    parser.add_argument(
        "--imbalance-strategy",
        default="smote",
        choices=["smotetomek", "adasyn", "borderline", "smote", "none", "class_weight", "auto"],
        help=(
            "Train-only imbalance / resampling strategy. The main campaign uses a uniform "
            "'smote' across all datasets; 'auto' selects per dataset and is reported as an ablation."
        ),
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Test size for inner validation split (default 0.25 for paper consistency).",
    )
    parser.add_argument(
        "--pearson-threshold",
        type=float,
        default=0.1,
        help="Relevance filter: drop metrics whose |corr| with the label is at or below this. 0 disables.",
    )
    parser.add_argument(
        "--collinearity-threshold",
        type=float,
        default=0.95,
        help="Redundancy filter: for metric pairs with |r| above this, drop the less label-relevant one. 0 disables.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel workers for EGSO particle evaluation (1 = sequential).",
    )
    parser.add_argument(
        "--search-subsample",
        type=int,
        default=0,
        help="Cap the search-time training partition to this many rows (0 = no cap). Final refits use all rows.",
    )
    parser.add_argument(
        "--search-cv",
        type=int,
        default=3,
        help="OOF folds for the stacking ensemble during the swarm search (final refit always uses 5).",
    )
    parser.add_argument(
        "--outputs-dir",
        default=None,
        help="Root for metrics/logs/plots (default: <repo>/outputs). Use separate roots per campaign variant.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Time 20 fitness evaluations per dataset, print a projected campaign runtime, then exit.",
    )
    parser.add_argument(
        "--egso-weights",
        type=str,
        default="0.4,0.3,0.3",
        help="Comma-separated alpha,beta,gamma for EGSO fitness: α·Acc + β·MCC + γ·AUC.",
    )
    parser.add_argument(
        "--lambda-interp",
        type=float,
        default=0.15,
        help="Explainability coefficient λ in EGSO fitness (SHAP-guided term).",
    )
    parser.add_argument(
        "--no-shap",
        action="store_true",
        help="Ablation: disable SHAP inside EGSO fitness (uses uniform weights).",
    )
    parser.add_argument(
        "--use-graphcodebert",
        action="store_true",
        help="Fuse GraphCodeBERT embeddings with metrics (PCA fit inside each CV fold).",
    )
    parser.add_argument(
        "--graphcodebert-pca",
        type=int,
        default=50,
        help="Number of PCA components for GraphCodeBERT embeddings inside each fold.",
    )
    parser.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Ablation: disable stacking; optimize and evaluate a single XGBoost model instead.",
    )
    parser.add_argument(
        "--export-shap",
        action="store_true",
        help="After training, write SHAP plots under outputs/shap/<dataset>/ for the last trained dataset.",
    )
    parser.add_argument(
        "--mealpy-baselines",
        action="store_true",
        help="After EGSO, run mealpy optimizers (PSO, GWO, WOA, SSA, HHO) on the same fitness surface.",
    )
    parser.add_argument(
        "--anti-gravity-scale",
        type=float,
        default=1.0,
        help="AGLFGOA only: scales anti-gravity term strength (default 1.0).",
    )
    args = parser.parse_args()

    if getattr(args, "outputs_dir", None):
        global OUTPUTS_DIR
        OUTPUTS_DIR = os.path.abspath(args.outputs_dir)
        os.makedirs(OUTPUTS_DIR, exist_ok=True)

    parts = [float(x.strip()) for x in str(args.fitness_weights).split(",") if x.strip()]
    if len(parts) != 4:
        raise SystemExit("--fitness-weights must have exactly four comma-separated floats.")
    fitness_weights = (parts[0], parts[1], parts[2], parts[3])

    eg = [float(x.strip()) for x in str(args.egso_weights).split(",") if x.strip()]
    if len(eg) != 3:
        raise SystemExit("--egso-weights must have exactly three comma-separated floats.")
    egso_weights = (eg[0], eg[1], eg[2])
    mealpy_list: list[str] = []
    if bool(getattr(args, "mealpy_baselines", False)):
        if mealpy_swarm.mealpy_available():
            mealpy_list = list(mealpy_swarm.list_mealpy_algorithm_keys())
        else:
            print("Warning: --mealpy-baselines requested but mealpy is not installed (pip install mealpy).", flush=True)

    if bool(getattr(args, "calibrate", False)):
        run_calibration(args, egso_weights)
        return

    all_metrics: list = []
    last_egso_artifacts = None
    last_dataset_for_shap: str | None = None
    feature_freq_by_dataset: dict = {}
    feature_names_by_dataset: dict[str, list[str]] = {}
    metrics_dir = _out("metrics")
    Path(metrics_dir).mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig(
        random_state=int(args.base_seed),
        n_runs=int(args.n_runs),
        n_folds=int(args.folds),
        n_particles=int(args.n_particles),
        max_iter=int(args.max_iter_egso),
        fitness_weights=fitness_weights,
        multi_objective_fitness=bool(args.multi_objective),
        imbalance_strategy=str(args.imbalance_strategy),
    )
    Path(metrics_dir, "experiment_config.json").write_text(cfg.to_json(), encoding="utf-8")

    def _save_partial_metrics() -> None:
        if not all_metrics:
            return
        pd.DataFrame(all_metrics).to_csv(os.path.join(metrics_dir, "full_results_partial.csv"), index=False)
        print(f"Saved partial metrics ({len(all_metrics)} rows) to {metrics_dir}/full_results_partial.csv", flush=True)

    try:
        for run in range(int(args.n_runs)):
            run_seed = int(args.base_seed) + int(run)
            seed_everything(run_seed)
            for dname in args.datasets:
                try:
                    X, y = load_dataset(dname)
                except FileNotFoundError as e:
                    print(f"Skip {dname}: {e}", flush=True)
                    continue
                feat_cols = get_active_feature_names()
                if isinstance(X, pd.DataFrame):
                    df = X.copy()
                else:
                    df = pd.DataFrame(np.asarray(X), columns=feat_cols)
                df[TARGET] = np.asarray(y).ravel()
                df = clean_dataset(df)
                X = df[feat_cols].values.astype(float)
                y = df[TARGET].values.astype(int)
                feature_names_by_dataset[str(dname)] = list(feat_cols)

                gcb_all = None
                if bool(getattr(args, "use_graphcodebert", False)):
                    try:
                        # Unsupervised embeddings: safe to compute for the whole dataset.
                        # PCA is still fit inside each CV fold (train-only) to avoid leakage.
                        from backend.src.graphcodebert_embedder import embed_dataframe

                        gcb_all = embed_dataframe(
                            df[feat_cols],
                            dataset_name=str(dname).lower(),
                            code_col=None,
                            cache_dir="artifacts/graphcodebert_embeddings",
                        ).astype(np.float32)
                    except Exception as ex:
                        print(f"[GraphCodeBERT] Disabled (error: {ex})", flush=True)
                        gcb_all = None
                n_splits = effective_cv_folds(y, int(args.folds))
                imb_used = (
                    suggest_imbalance_strategy(y, dataset_key=str(dname))
                    if str(args.imbalance_strategy).lower() == "auto"
                    else str(args.imbalance_strategy)
                )
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=run_seed)
                for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]

                    if gcb_all is not None:
                        try:
                            from sklearn.decomposition import PCA

                            n_comp = int(getattr(args, "graphcodebert_pca", 50))
                            n_comp = max(2, min(n_comp, int(gcb_all.shape[1])))
                            pca = PCA(n_components=n_comp, random_state=run_seed)
                            gcb_tr = pca.fit_transform(gcb_all[train_idx])
                            gcb_te = pca.transform(gcb_all[test_idx])
                            X_train = np.concatenate([X_train.astype(np.float32), gcb_tr.astype(np.float32)], axis=1)
                            X_test = np.concatenate([X_test.astype(np.float32), gcb_te.astype(np.float32)], axis=1)
                            if fold == 0:
                                feature_names_by_dataset[str(dname)] = list(feat_cols) + [
                                    f"gcb_pca_{i}" for i in range(gcb_tr.shape[1])
                                ]
                        except Exception as ex:
                            print(f"[GraphCodeBERT] Fold fusion skipped: {ex}", flush=True)
                    fold_call = lambda: run_one_fold(  # noqa: E731
                        X_train,
                        y_train,
                        X_test,
                        y_test,
                        dname,
                        run_egso=not args.no_egso,
                        run_baselines=not args.no_baselines,
                        egso_variant=args.egso_variant,
                        use_ensemble=not bool(getattr(args, "no_ensemble", False)),
                        fold_idx=fold,
                        n_particles_egso=args.n_particles,
                        max_iter_egso=args.max_iter_egso,
                        multi_objective=args.multi_objective,
                        imbalance_strategy=imb_used,
                        run_seed=run_seed,
                        test_size=args.test_size,
                        pearson_threshold=args.pearson_threshold if getattr(args, "pearson_threshold", 0.0) > 0 else None,
                        collinearity_threshold=(
                            args.collinearity_threshold if getattr(args, "collinearity_threshold", 0.0) > 0 else None
                        ),
                        n_jobs=int(args.n_jobs),
                        search_subsample=int(args.search_subsample) or None,
                        search_cv=int(args.search_cv),
                        fitness_weights=fitness_weights,
                        egso_weights=egso_weights,
                        lambda_interp=float(getattr(args, "lambda_interp", 0.15)),
                        use_shap=not bool(getattr(args, "no_shap", False)),
                        use_levy=not bool(args.disable_levy),
                        use_abc_local=not bool(args.disable_abc_local),
                        feature_freq_by_dataset=feature_freq_by_dataset,
                        mealpy_algorithms=mealpy_list or None,
                        anti_gravity_scale=float(getattr(args, "anti_gravity_scale", 1.0)),
                    )
                    try:
                        results, _, egso_artifacts = fold_call()
                    except KeyboardInterrupt:
                        raise
                    except Exception as ex:
                        # One bad fold should cost that fold, not the whole campaign.
                        print(f"[Fold FAILED] {dname} run={run} fold={fold}: {type(ex).__name__}: {ex}", flush=True)
                        traceback.print_exc()
                        continue
                    if egso_artifacts is not None:
                        last_egso_artifacts = egso_artifacts
                        last_dataset_for_shap = str(dname)
                    for model_name, data in results.items():
                        all_metrics.append(
                            {
                                "dataset": dname,
                                "fold": fold,
                                "model": model_name,
                                "run": run,
                                **data["metrics"],
                            }
                        )

                try:
                    log_path = get_log_path(_out("logs"))
                    if os.path.isfile(log_path):
                        df_log = pd.read_csv(log_path)
                        sub = df_log[df_log["dataset_name"] == dname]
                        if not sub.empty:
                            model_times = sub.groupby("model_name")["training_time"].sum().to_dict()
                            plot_training_time_comparison(dname, model_times, base_dir=_out("plots"))
                except Exception:
                    pass

                # Checkpoint after every dataset: a multi-hour campaign must not lose
                # everything to a crash in the last dataset.
                _save_partial_metrics()
    except KeyboardInterrupt:
        print("\nKeyboardInterrupt: saving partial metrics…", flush=True)
        _save_partial_metrics()
        raise

    if all_metrics:
        df_metrics = pd.DataFrame(all_metrics)
        df_metrics.to_csv(os.path.join(metrics_dir, "full_results_per_run.csv"), index=False)
        agg = df_metrics.groupby(["dataset", "model"]).agg(["mean", "std"]).round(4)
        agg.to_csv(os.path.join(metrics_dir, "metrics_aggregated.csv"))
        if int(args.n_runs) > 1:
            num_cols = [
                c
                for c in df_metrics.columns
                if c not in ("dataset", "model", "fold", "run") and pd.api.types.is_numeric_dtype(df_metrics[c])
            ]
            rows30 = []
            for (ds, m), grp in df_metrics.groupby(["dataset", "model"]):
                rec: dict = {"dataset": ds, "model": m, "n_runs": int(args.n_runs)}
                for c in num_cols:
                    rec[f"{c}_mean"] = float(grp[c].mean())
                    rec[f"{c}_std"] = float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0
                rec["won"] = False
                rec["won_vs_second_pvalue"] = float("nan")
                rows30.append(rec)
            df30 = pd.DataFrame(rows30)
            if not df30.empty and "f1_mean" in df30.columns and int(args.n_runs) >= 2:
                from scipy.stats import wilcoxon

                for ds in df30["dataset"].unique():
                    grp_ds = df30[df30["dataset"] == ds].sort_values("f1_mean", ascending=False)
                    if len(grp_ds) < 2:
                        continue
                    best_m = str(grp_ds.iloc[0]["model"])
                    sec_m = str(grp_ds.iloc[1]["model"])
                    dsub = df_metrics[df_metrics["dataset"] == ds]
                    ra = dsub[dsub["model"] == best_m].groupby("run")["f1"].mean()
                    rb = dsub[dsub["model"] == sec_m].groupby("run")["f1"].mean()
                    common = ra.index.intersection(rb.index)
                    a = np.asarray(ra.loc[common], dtype=float)
                    b = np.asarray(rb.loc[common], dtype=float)
                    try:
                        if len(a) >= 2:
                            _, p = wilcoxon(a, b, zero_method="zsplit")
                            pv = float(p)
                        else:
                            pv = 1.0
                    except Exception:
                        pv = 1.0
                    if grp_ds.iloc[0]["f1_mean"] > grp_ds.iloc[1]["f1_mean"] and pv < 0.05:
                        idx = (df30["dataset"] == ds) & (df30["model"] == best_m)
                        df30.loc[idx, "won"] = True
                        df30.loc[idx, "won_vs_second_pvalue"] = pv
                    else:
                        idx = (df30["dataset"] == ds) & (df30["model"] == best_m)
                        df30.loc[idx, "won_vs_second_pvalue"] = pv
            df30.to_csv(os.path.join(metrics_dir, "full_results_30runs.csv"), index=False)
            if "won" in df30.columns:
                try:
                    heat = df30.pivot(index="model", columns="dataset", values="won").astype(float)
                    heat.to_csv(os.path.join(metrics_dir, "win_loss_heatmap.csv"))
                except Exception:
                    pass
        if int(args.n_runs) > 1:
            fr = df_metrics[df_metrics["run"] == int(args.n_runs) - 1].drop(columns=["run"], errors="ignore")
        else:
            fr = df_metrics.drop(columns=["run"], errors="ignore")
        fr.to_csv(os.path.join(metrics_dir, "full_results.csv"), index=False)
        with open(os.path.join(metrics_dir, "metrics_per_fold.json"), "w") as f:
            json.dump(all_metrics, f, indent=2)

        by_dataset = df_metrics.groupby(["dataset", "model"])["f1"].mean().unstack(fill_value=0)
        if by_dataset.shape[1] >= 2:
            fried = friedman_test(by_dataset.values)
            with open(os.path.join(metrics_dir, "friedman.json"), "w") as f:
                json.dump(fried, f)
            try:
                nem = nemenyi_posthoc(by_dataset.values, method_names=list(by_dataset.columns))
                np.savetxt(os.path.join(metrics_dir, "nemenyi.csv"), nem, delimiter=",")
            except Exception:
                pass
            stat_dir = os.path.join(metrics_dir, "statistical")
            os.makedirs(stat_dir, exist_ok=True)
            datasets_order = list(by_dataset.index)
            results_dict = {
                str(algo): [float(by_dataset.loc[ds, algo]) for ds in datasets_order]
                for algo in by_dataset.columns
            }
            try:
                generate_full_statistical_report(
                    results_dict,
                    by_dataset.values,
                    list(by_dataset.columns),
                    stat_dir,
                )
            except Exception as ex:
                print("Statistical report skipped:", ex, flush=True)

        for ds, counts in feature_freq_by_dataset.items():
            arr = np.asarray(counts, dtype=float).ravel()
            sub_ds = df_metrics[df_metrics["dataset"] == ds]
            denom = max(1, int(sub_ds.drop_duplicates(subset=["run", "fold"]).shape[0]))
            names = (feature_names_by_dataset.get(str(ds)) or get_active_feature_names())[: len(arr)]
            out_rows = [
                {"feature": names[i], "selection_count": int(arr[i]), "selection_rate": float(arr[i]) / float(denom)}
                for i in range(len(names))
            ]
            pd.DataFrame(out_rows).to_csv(
                os.path.join(metrics_dir, f"feature_frequency_{ds}.csv"),
                index=False,
            )

        plot_swarm_traces(os.path.join(_out("logs"), "swarm"), _out("plots"))
        print(f"Pipeline done. Metrics, logs and plots under {OUTPUTS_DIR}/.")

    # Save best EHSO model for Flask if we have one
    models_dir = _out("models")
    os.makedirs(models_dir, exist_ok=True)
    if last_dataset_for_shap is not None:
        feat_out = list(
            feature_names_by_dataset.get(str(last_dataset_for_shap)) or get_active_feature_names()
        )
    else:
        feat_out = get_active_feature_names()
    with open(os.path.join(models_dir, "config.json"), "w") as f:
        json.dump({"default_model": "ehso", "feature_names": feat_out}, f, indent=2)
    if last_egso_artifacts is not None:
        import joblib
        model, mask, scaler, best_thr = last_egso_artifacts
        joblib.dump(model, os.path.join(models_dir, "ehso_ensemble.pkl"))
        np.save(os.path.join(models_dir, "ehso_mask.npy"), mask)
        if scaler is not None:
            joblib.dump(scaler, os.path.join(models_dir, "ehso_scaler.pkl"))
        meta = {
            "threshold": float(best_thr) if best_thr is not None else 0.3,
            "feature_names": feat_out,
        }
        with open(os.path.join(models_dir, "ehso_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print("EHSO model saved to outputs/models/.")
        if bool(getattr(args, "export_shap", False)) and last_dataset_for_shap:
            try:
                from research_pipeline.explainability import generate_shap_plots

                Xs, _y = load_dataset(last_dataset_for_shap)
                Xmat = np.asarray(Xs.values if hasattr(Xs, "values") else Xs, dtype=float)
                if scaler is not None:
                    Xmat = scaler.transform(Xmat)
                if mask is not None:
                    idx = np.where(np.asarray(mask).ravel() > 0)[0]
                    Xmat = Xmat[:, idx]
                    fnames = [feat_out[i] for i in idx]
                else:
                    fnames = feat_out
                repo_root = Path(__file__).resolve().parents[1]
                generate_shap_plots(
                    model,
                    Xmat[: min(300, len(Xmat))],
                    fnames,
                    last_dataset_for_shap,
                    out_root=repo_root / "outputs" / "shap",
                )
                print(f"SHAP assets written under outputs/shap/{last_dataset_for_shap}/", flush=True)
            except Exception as ex:
                print("export-shap skipped:", ex, flush=True)
    print("Done.")


if __name__ == "__main__":
    main()
