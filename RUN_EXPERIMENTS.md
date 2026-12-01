# Remaining experiments (compute only - no pipeline changes)

Run from the repository root with the pinned environment (`pip install -r requirements.txt`).
Windows PowerShell: replace `PYTHONPATH=. python` with `$env:PYTHONPATH="."; python`.
All scripts are resumable: if one stops, run the same command again and it continues.

## 1. Full ablation (all 12 datasets, both seeds, full budget, lambda sweep)
    PYTHONPATH=. python tools/run_ablation_full.py --datasets CM1 JM1 KC1 KC3 KC4 MC1 MC2 MW1 PC1 PC2 PC3 PC4 --seeds 42 43 --lambdas 0 0.05 0.15 0.30 --uniform --particles 20 --iters 20 --folds 5 --n-jobs 5 --out outputs/ablation/ablation_full.csv
Output: outputs/ablation/ablation_full.csv (F1, MCC, AUC, |S|, H(S), selected mask per fold and variant).

## 2. Equal-budget HSoMLSDP comparison incl. JM1, both seeds
    PYTHONPATH=. python tools/rerun_hsomlsdp_equal_budget.py outputs/hsomlsdp_equal_budget_full.csv "KC4 MC2 MW1 KC3 CM1 PC1 PC4 PC3 KC1 PC2 MC1 JM1" 42,43
Output: outputs/hsomlsdp_equal_budget_full.csv

## 3. Second seed for EGSO-GFGOA (seed 43)
    PYTHONPATH=. python -m research_pipeline.main_pipeline --folds 5 --n-runs 1 --base-seed 43 --n-particles 20 --max-iter-egso 20 --imbalance-strategy smote --lambda-interp 0.15 --egso-weights 0.4,0.3,0.3 --pearson-threshold 0.1 --collinearity-threshold 0.95 --n-jobs 5 --search-subsample 3000 --search-cv 3 --egso-variant GFGOA --no-baselines --outputs-dir outputs_gfgoa_seed43
Output: outputs_gfgoa_seed43/metrics/full_results_per_run.csv (rows have run=0; they are seed 43).

When finished, send the three output CSVs; the paper, Tables II-V and the validator will be updated from them.
