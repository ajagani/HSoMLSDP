#!/usr/bin/env bash
# Main experimental campaign for the EGSO paper.
#
# Two passes over the same 12 NASA MDP datasets:
#   A. EGSO-LFGOA plus every baseline and standalone-swarm comparator -> outputs/
#   B. EGSO-GFGOA only (baselines would be identical)               -> outputs_gfgoa/
#
# Run sequentially: the box has 6 cores and each pass already uses 5 workers.
set -u

# Cheapest datasets first: the pipeline checkpoints after every dataset, so this
# order maximises how much usable data survives an interruption.
DATASETS="KC4 MC2 MW1 KC3 CM1 PC1 PC4 PC3 KC1 PC2 MC1 JM1"
COMMON="--folds 5 --n-runs 2 --base-seed 42 \
  --n-particles 20 --max-iter-egso 20 \
  --imbalance-strategy smote --lambda-interp 0.15 \
  --egso-weights 0.4,0.3,0.3 \
  --pearson-threshold 0.1 --collinearity-threshold 0.95 \
  --n-jobs 5 --search-subsample 3000 --search-cv 3"

echo "=== Pass A: EGSO-LFGOA + baselines ($(date)) ==="
python3 -W ignore -m research_pipeline.main_pipeline \
  --datasets $DATASETS $COMMON \
  --egso-variant LFGOA --export-shap \
  --outputs-dir outputs
echo "=== Pass A done ($(date)) ==="

echo "=== Pass B: EGSO-GFGOA ($(date)) ==="
# One seed for GFGOA is enough for the optimizer table — LFGOA already has two.
python3 -W ignore -m research_pipeline.main_pipeline \
  --datasets $DATASETS \
  --folds 5 --n-runs 1 --base-seed 42 \
  --n-particles 20 --max-iter-egso 20 \
  --imbalance-strategy smote --lambda-interp 0.15 \
  --egso-weights 0.4,0.3,0.3 \
  --pearson-threshold 0.1 --collinearity-threshold 0.95 \
  --n-jobs 5 --search-subsample 3000 --search-cv 3 \
  --egso-variant GFGOA --no-baselines \
  --outputs-dir outputs_gfgoa
echo "=== Pass B done ($(date)) ==="

echo "CAMPAIGN_COMPLETE"
