# EGSO-SDP: Explainability-Guided Swarm Optimization for Software Defect Prediction
Code, data, and fold-level logs for the paper
> A. Jagani and B. Indira, "Explainability-Guided Swarm Optimization for Software Defect Prediction,"
> in *Proc. 9th IEEE Pune Section International Conference (IEEE PuneCon 2026)*, Pune, India, Dec. 2026.
EGSO embeds the concentration of SHAP attributions directly in the fitness function of a hybrid swarm
optimizer. A grasshopper optimizer (Lévy-flight variant LFGOA or gravitational variant GFGOA) with an
artificial bee colony (ABC) local step jointly searches a binary feature mask and the hyperparameters of a
stacking ensemble (Decision Tree, Random Forest, XGBoost; logistic meta-learner). The fitness is
```
F = 0.4·ACC + 0.3·MCC + 0.3·AUC + λ·H(S),    H(S) = Σ_{i∈S} w_i²,    w_i = |φ_i| / Σ_j |φ_j|
```
where φ are TreeExplainer SHAP values of the XGBoost base learner on the inner validation split and
λ = 0.15 by default.
---
## Contents
| Path | Description |
|---|---|
| `research_pipeline/` | Pipeline source: data loading and preprocessing, EGSO optimizer, stacking ensemble, baselines, evaluation, SHAP |
| `MDP/` | The 12 NASA MDP datasets (CM1, JM1, KC1, KC3, KC4, MC1, MC2, MW1, PC1, PC2, PC3, PC4) |
| `tools/` | Experiment scripts (campaign, swarm-baseline re-run, ablations, equal-budget comparison) |
| `outputs/` | Logs of the main campaign: fold-level metrics, ablation, stability, budget grid, SHAP, convergence, runtime |
| `outputs_gfgoa/` | Logs of the EGSO-GFGOA campaign (seed 42) |
| `paper_stats.py` | Regenerates Tables II–IV, the Friedman/Nemenyi statistics and feature-selection rates |
| `ablation_stats.py` | Regenerates Table V (component ablation) |
| `equal_budget_stats.py` | Regenerates the equal-budget EGSO vs. HSoMLSDP comparison (Section IV-B) |
| `validation/` | Paper-versus-code validator and reproduction reports |
| `RUN_EXPERIMENTS.md` | Commands for the extended experiments (full ablation, λ sweep, additional seeds) |
| `requirements.txt` | Pinned library versions |
---
## Requirements
- Python 3.10–3.12
- CPU only; no GPU is required. The reported runs used Windows 11, an Intel Core i5 CPU and 16 GB RAM
  with five parallel workers.
- Pinned packages (see `requirements.txt`): scikit-learn 1.4.2, XGBoost 2.0.3, imbalanced-learn 0.12.3,
  SHAP 0.45.0, LightGBM 4.3.0, CatBoost 1.2.5, NumPy, pandas, SciPy, Matplotlib.
The pinned versions matter: with them, re-running the code reproduces the logged fold metrics exactly.
## Installation
(If you download the repository as a ZIP from GitHub, unzip it and `cd` into the extracted `HSoMLSDP-main` folder instead of cloning.)
**Windows (PowerShell)**
```powershell
git clone https://github.com/ajagani/HSoMLSDP.git
cd HSoMLSDP
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "."
```
**Linux / macOS**
```bash
git clone https://github.com/ajagani/HSoMLSDP.git
cd HSoMLSDP
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.
```
---
## Quick start: reproduce the paper's numbers (no training, seconds)
```bash
python paper_stats.py          # Tables II–IV, Friedman (χ² = 27.08), Nemenyi CD = 4.810
python ablation_stats.py       # Table V
python equal_budget_stats.py   # EGSO-LFGOA 0.379 vs HSoMLSDP-LFGOA (20×20) 0.374, p = 0.76
```
## Running the experiments
All commands are run from the repository root with the environment activated. Windows users should
write paths with `\`. Long runs can be resumed by re-running the same command where noted.
**Smoke test (≈5–10 min)**
```bash
python -W ignore -m research_pipeline.main_pipeline --datasets KC4 --folds 5 --n-runs 1 --base-seed 42 \
  --n-particles 5 --max-iter-egso 5 --imbalance-strategy smote --lambda-interp 0.15 --egso-weights 0.4,0.3,0.3 \
  --pearson-threshold 0.1 --collinearity-threshold 0.95 --n-jobs 5 --search-subsample 3000 --search-cv 3 \
  --egso-variant LFGOA --outputs-dir outputs_test
```
**Main campaign (EGSO-LFGOA and all baselines; seeds 42 and 43; several hours)**
```bash
python -W ignore -m research_pipeline.main_pipeline \
  --datasets KC4 MC2 MW1 KC3 CM1 PC1 PC4 PC3 KC1 PC2 MC1 JM1 \
  --folds 5 --n-runs 2 --base-seed 42 --n-particles 20 --max-iter-egso 20 \
  --imbalance-strategy smote --lambda-interp 0.15 --egso-weights 0.4,0.3,0.3 \
  --pearson-threshold 0.1 --collinearity-threshold 0.95 --n-jobs 5 \
  --search-subsample 3000 --search-cv 3 --egso-variant LFGOA --export-shap \
  --outputs-dir outputs_rerun
```
**EGSO-GFGOA (seed 42)**: same command with `--n-runs 1 --egso-variant GFGOA --no-baselines --outputs-dir outputs_gfgoa_rerun`.
On Linux/macOS, `bash tools/run_campaign.sh` runs both passes, writing into `outputs/` and `outputs_gfgoa/`
(back up the shipped logs first).
**Swarm baselines with leakage-free fitness** (resumable)
```bash
python tools/rerun_swarm_baselines.py outputs_rerun/swarm_baselines_fixed.csv
```
**Component ablation** (resumable)
```bash
python tools/run_ablation_extended.py                                                 # CM1, KC1: S1–S5
python tools/run_ablation_more.py KC4,MC2,MW1,KC3 S3_LFGOA_ABC,S7_lambda0,S8_uniform  # extension to six datasets
```
**Equal-budget HSoMLSDP comparison** (resumable)
```bash
python tools/rerun_hsomlsdp_equal_budget.py outputs/hsomlsdp_equal_budget.csv "KC4 MC2 MW1 KC3 CM1 PC1 PC4 PC3 KC1 PC2 MC1" 42
```
**Planned extended experiments (not yet run; not reported in the paper).** A full 12-dataset ablation with a
λ sweep, an equal-budget comparison including JM1 with both seeds, and a second EGSO-GFGOA seed. The scripts and
commands are in `RUN_EXPERIMENTS.md`; the paper lists these as future work.
---
## Where each result in the paper comes from
| Paper item | Produced by | Data file | Regenerated by |
|---|---|---|---|
| Table I | data loader | `outputs/metrics/dataset_characteristics.csv` | — |
| Tables II–IV, Fig. 1 | main campaign + swarm-baseline re-run | `outputs/metrics/full_results_per_run.csv`, `outputs/swarm_baselines_fixed.csv`, `outputs_gfgoa/metrics/full_results_per_run.csv` | `paper_stats.py` |
| Table V | `tools/run_ablation_extended.py`, `tools/run_ablation_more.py` | `outputs/ablation/ablation_folds.csv` | `ablation_stats.py` |
| Equal-budget comparison (Sec. IV-B) | `tools/rerun_hsomlsdp_equal_budget.py` | `outputs/hsomlsdp_equal_budget.csv` | `equal_budget_stats.py` |
| Fig. 2 | main campaign | `outputs/logs/swarm/convergence_*.csv` | — |
| Fig. 3 | main campaign (`--export-shap`) | `outputs/shap/JM1/` | — |
| Stability (CV = 0.145) | stability study | `outputs/stability/` | — |
| Particle–iteration grid | sensitivity study | `outputs/paper_tables/t12_sensitivity.csv` | — |
| Runtime | main campaign | `outputs/paper_tables/t10_runtime.csv` | — |
## Pipeline (per outer fold)
1. Once per dataset, before cross-validation: duplicate removal and median imputation.
2. Stratified 5-fold outer CV; the training part is split 75/25 into inner training and validation sets.
3. Fitted on the inner training set only, in order: standardization, IQR outlier removal (majority class),
   relevance filter (|r| ≤ 0.1 with the label dropped), redundancy filter (|r| > 0.95), SMOTE.
4. EGSO search (20 particles × 20 iterations) scored on the inner validation split; search set capped at 3,000 rows.
5. Final stacking refit (5-fold out-of-fold meta-features), F1-optimal threshold chosen on the inner validation split.
6. Evaluation on the untouched outer test fold (defect-class F1, MCC, AUC, G-mean, and others).
## Reproducibility
- Seeds: 42 and 43 (`--base-seed 42 --n-runs 2`); EGSO-GFGOA used seed 42 only.
- Verified by re-execution with the pinned versions: six non-swarm baselines (90/90 folds), EGSO-LFGOA on KC4
  (5/5 folds) and the original ablation reproduce the logged metrics exactly (`validation/reproduction_report.txt`).
- `validation/validate_paper.py` checks 119 claims of the paper against this repository.
## Known limitations
These are reported in the paper (Section VI) and left unchanged so that the code matches the published results:
- SMOTE is applied before the out-of-fold stacking split, so synthetic samples can reach the meta-learner's
  training folds (the outer test fold is unaffected).
- Duplicate removal and median imputation run on the full dataset before cross-validation.
- If a SHAP computation fails during the search, uniform attribution weights are substituted without logging.
- Fitness uses a 0.5 decision threshold; the final model uses a tuned threshold.
- Convergence logs are named per dataset and fold only, so the second seed overwrites the first (Fig. 2 shows one seed).
- The swarm-baseline rows in `outputs/metrics/full_results_per_run.csv` come from an earlier version that scored
  fitness on the outer test fold. The paper reports the leakage-free re-run in `outputs/swarm_baselines_fixed.csv`
  instead; `paper_stats.py` uses the corrected file.
## Data
NASA Metrics Data Program (MDP) defect datasets in their cleaned form (Shepperd et al., IEEE TSE 2013),
redistributed from the public PROMISE/NASA MDP repository.
## Acknowledgment of base code
The swarm components and baseline structure build on the HSoMLSDP implementation from
https://github.com/NikhithaReddy-2224/HSoMLSDP-Hybrid-Swarm-Optimized-Machine-Learning-Framework-for-software-defect-prediction,
which implements M. Das, B. R. Mohan, and R. M. R. Guddeti, "HSoMLSDP: A hybrid swarm-optimized machine learning
framework for software defect prediction," *IEEE Access*, vol. 13, pp. 61161–61180, 2025.
## Citation
```bibtex
@inproceedings{jagani2026egso,
  author    = {Alpa Jagani and B. Indira},
  title     = {Explainability-Guided Swarm Optimization for Software Defect Prediction},
  booktitle = {Proc. 9th IEEE Pune Section International Conference (PuneCon)},
  address   = {Pune, India},
  year      = {2026}
}
```
## Contact
Alpa Jagani — alpajagani4@gmail.com  
Dr. B. Indira — bindira_mca@cbit.ac.in  
Department of Computer Applications, Chaitanya Bharathi Institute of Technology (A), Hyderabad, India
