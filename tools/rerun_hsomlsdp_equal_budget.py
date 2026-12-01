"""Re-run the four swarm baselines (HSoMLSDP-LFGOA/GFGOA, ABC, GOA) with the fixed code
(fitness on the inner validation split), using the run_campaign.sh protocol. Non-swarm
baselines are skipped (they reproduce bit-exactly from the logs). Resumable."""
import os, sys, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from research_pipeline.config import seed_everything
from research_pipeline.data_loader import TARGET, clean_dataset, effective_cv_folds, get_active_feature_names, load_dataset
from research_pipeline import main_pipeline as mp
OUT = sys.argv[1] if len(sys.argv) > 1 else 'swarm_baselines_fixed.csv'
mp.set_outputs_dir(os.path.join(os.path.dirname(os.path.abspath(OUT)), 'outputs_equal_budget'))
def _skip(*a, **k): raise RuntimeError('skipped')
mp.train_baseline = _skip
import numpy as _np
from research_pipeline.egso_optimizer import LFGOA_ABC
def hsomlsdp_lfgoa_equal_budget(X_train, y_train, X_val, y_val, n_features, max_iter=10):
    # Same as baselines.train_lfgoa_abc_xgb, but with EGSO's 20 particles x 20 iterations.
    opt = LFGOA_ABC(n_particles=20, n_features=n_features, max_iter=20)
    _, _, model, mask, _ = opt.optimize(X_train, y_train, X_val, y_val, xgb_only=True)
    idx = _np.where(mask > 0)[0]; X_va = X_val[:, idx]
    return model, mask, model.predict(X_va), model.predict_proba(X_va)
mp.train_lfgoa_abc_xgb = hsomlsdp_lfgoa_equal_budget
mp.train_gfgoa_abc_xgb = _skip; mp.train_standalone_abc = _skip; mp.train_standalone_goa = _skip
DATASETS = (sys.argv[2] if len(sys.argv) > 2 else "KC4 MC2 MW1 KC3 CM1").split()
done = set()
if os.path.exists(OUT):
    d = pd.read_csv(OUT); done = {(r.run, r.dataset, r.fold) for r in d.itertuples()}
SEEDS = [int(x) for x in (sys.argv[3].split(',') if len(sys.argv) > 3 else ['42'])]
for run in [sd - 42 for sd in SEEDS]:
    rs = 42 + run; seed_everything(rs)
    for ds in DATASETS:
        X, y = load_dataset(ds); fc = get_active_feature_names()
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=fc)
        df[TARGET] = np.asarray(y).ravel(); df = clean_dataset(df)
        X = df[fc].values.astype(float); y = df[TARGET].values.astype(int)
        skf = StratifiedKFold(n_splits=effective_cv_folds(y, 5), shuffle=True, random_state=rs)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            if (run, ds, fold) in done: continue
            t = time.time()
            res, _, _ = mp.run_one_fold(X[tr], y[tr], X[te], y[te], ds, run_egso=False, run_baselines=True, egso_variant='LFGOA',
                use_ensemble=True, fold_idx=fold, n_particles_egso=20, max_iter_egso=20, multi_objective=False, imbalance_strategy='smote',
                run_seed=rs, test_size=0.25, pearson_threshold=0.1, collinearity_threshold=0.95, n_jobs=1, search_subsample=3000,
                search_cv=3, fitness_weights=(0.4, 0.3, 0.2, 0.1), egso_weights=(0.4, 0.3, 0.3), lambda_interp=0.15, use_shap=True,
                use_levy=True, use_abc_local=True, feature_freq_by_dataset={}, mealpy_algorithms=None, anti_gravity_scale=1.0)
            rows = [dict(run=run, dataset=ds, fold=fold, model=k, **v['metrics']) for k, v in res.items()]
            pd.DataFrame(rows).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
            print('DONE', run, ds, fold, len(rows), round(time.time() - t, 1), flush=True)
print('ALL_DONE')
