"""Full ablation: EGSO-LFGOA with a lambda sweep and the uniform-weight (size-only) control, on any datasets,
seeds and budget. Calls the unmodified pipeline (research_pipeline.main_pipeline.run_one_fold). Resumable.

Example (all 12 datasets, both seeds, full 20x20 budget, lambda sweep):
  python tools/run_ablation_full.py --datasets CM1 JM1 KC1 KC3 KC4 MC1 MC2 MW1 PC1 PC2 PC3 PC4 \
      --seeds 42 43 --lambdas 0 0.05 0.15 0.30 --uniform --particles 20 --iters 20 --folds 5 --n-jobs 5 \
      --out outputs/ablation/ablation_full.csv
"""
import argparse, os, time, numpy as np, pandas as pd, warnings
from sklearn.model_selection import StratifiedKFold, train_test_split
warnings.filterwarnings("ignore")
from research_pipeline.config import seed_everything
from research_pipeline.data_loader import TARGET, clean_dataset, effective_cv_folds, load_dataset, get_fold_data
from research_pipeline.main_pipeline import run_one_fold, set_outputs_dir
from research_pipeline.explainability import shap_global_and_values

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[42])
ap.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.15])
ap.add_argument("--uniform", action="store_true", help="also run the uniform-weight (size-only) control at lambda=0.15")
ap.add_argument("--particles", type=int, default=20)
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--n-jobs", type=int, default=5)
ap.add_argument("--out", default="outputs/ablation/ablation_full.csv")
a = ap.parse_args()
set_outputs_dir("outputs_ablation_full")
variants = [(f"lambda_{l:g}", l, True) for l in a.lambdas] + ([("uniform_0.15", 0.15, False)] if a.uniform else [])
done = set()
if os.path.exists(a.out):
    d = pd.read_csv(a.out); done = {(r.variant, r.dataset, r.seed, r.fold) for r in d.itertuples()}
for rs in a.seeds:
    for ds in a.datasets:
        seed_everything(rs)
        X, y = load_dataset(ds); df = X.copy(); df[TARGET] = np.asarray(y).ravel(); df = clean_dataset(df)
        fc = [c for c in df.columns if c != TARGET]; Xn = df[fc].values.astype(float); yn = df[TARGET].values.astype(int)
        skf = StratifiedKFold(n_splits=effective_cv_folds(yn, a.folds), shuffle=True, random_state=rs)
        for name, lam, shp in variants:
            for fold, (tr, te) in enumerate(skf.split(Xn, yn)):
                if (name, ds, rs, fold) in done: continue
                seed_everything(rs); t = time.time()
                res, _, _ = run_one_fold(Xn[tr], yn[tr], Xn[te], yn[te], ds, run_egso=True, run_baselines=False, egso_variant="LFGOA",
                    fold_idx=fold, n_particles_egso=a.particles, max_iter_egso=a.iters, multi_objective=False, imbalance_strategy="smote",
                    run_seed=rs, lambda_interp=float(lam), use_shap=bool(shp), use_levy=True, use_abc_local=True, n_jobs=a.n_jobs,
                    pearson_threshold=0.1, collinearity_threshold=0.95, search_cv=3, search_subsample=3000)
                r = res["EHSO_LFGOA"]; m = r["metrics"]; mask = np.asarray(r["mask"]).astype(int)
                Xtr_i, Xva_i, ytr_i, yva_i = train_test_split(Xn[tr], yn[tr], test_size=0.25, random_state=rs, stratify=yn[tr])
                _, _, Xva_s, _, _, _ = get_fold_data(Xtr_i, ytr_i, Xva_i, yva_i, scale_fit_on_train=True, random_state=rs, scaler_kind="standard",
                    apply_iqr_outlier_removal=True, imbalance_strategy="smote", dataset_key=ds, pearson_threshold=0.1, collinearity_threshold=0.95)
                idx = np.where(mask > 0)[0]
                ma, _ = shap_global_and_values(r["model"], Xva_s[:, idx], max_samples=min(200, len(Xva_s)), fast=True)
                w = np.abs(np.asarray(ma, float).ravel()); w = w / w.sum()
                row = dict(variant=name, lam=lam, shap=shp, dataset=ds, seed=rs, fold=fold, f1=m["f1"], mcc=m["mcc"], auc=m["auc_roc"],
                           n_sel=int(len(idx)), H=float(np.dot(w, w)), mask="".join(map(str, mask)), secs=round(time.time() - t, 1))
                pd.DataFrame([row]).to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
                print("DONE", name, ds, rs, fold, round(row["f1"], 3), row["n_sel"], round(row["H"], 3), row["secs"], flush=True)
print("ALL_DONE")
