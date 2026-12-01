"""Reproduce the statistics reported in the EGSO paper (Tables II-IV, Friedman/Nemenyi,
feature-selection rates) from the fold-level campaign logs. Run from the repository root:
    python paper_stats.py
"""
import glob
import numpy as np
import pandas as pd
from scipy import stats

main = pd.read_csv("outputs/metrics/full_results_per_run.csv")          # 11 methods, seeds 42 and 43
gf = pd.read_csv("outputs_gfgoa/metrics/full_results_per_run.csv")      # EGSO-GFGOA, seed 42
# Swarm baselines: use the leakage-free re-run (tools/rerun_swarm_baselines.py) instead of the
# original campaign rows, which scored fitness on the outer test fold.
swf = pd.read_csv("outputs/swarm_baselines_fixed.csv").drop_duplicates(["run", "dataset", "fold", "model"], keep="last")
main = pd.concat([main[~main.model.isin(swf.model.unique())], swf[main.columns.intersection(swf.columns)]])
d = pd.concat([main, gf.assign(model="EHSO_GFGOA")])

cols = ["accuracy", "precision_defect", "recall_defect", "f1_defect", "mcc", "auc_roc", "g_mean"]
per_ds = d.groupby(["model", "dataset"])[cols].mean()
F = per_ds["f1_defect"].unstack()                                       # methods x datasets
ranks = F.rank(ascending=False, axis=0).mean(axis=1)
t2 = per_ds.groupby("model").mean().assign(rank=ranks).sort_values("rank")
print("TABLE II (dataset-equal means)\n", t2.round(3).to_string(), "\n")

std = d.groupby(["model", "dataset"]).f1_defect.std(ddof=1).unstack()
print("TABLE III (F1 mean +- std over test folds)\n",
      (F.round(2).astype(str) + " +- " + std.round(2).astype(str)).to_string(), "\n")

k, n = F.shape
chi = stats.friedmanchisquare(*[F.loc[m].values for m in F.index])
cd = 3.268 * np.sqrt(k * (k + 1) / (6 * n))                             # q_0.05 for k = 12
print(f"Friedman chi2={chi.statistic:.2f} df={k-1} p={chi.pvalue:.2e}; Nemenyi CD={cd:.3f}; "
      f"rank span={ranks.max()-ranks.min():.2f}\n")

ref = F.loc["EHSO_LFGOA"]
rows = []
for m in F.index.drop("EHSO_LFGOA"):
    diff = ref - F.loc[m]
    w = stats.wilcoxon(ref, F.loc[m])
    rows.append(dict(method=m, F1=F.loc[m].mean(), dF1=diff.mean(), W=w.statistic, p=w.pvalue,
                     d_z=diff.mean() / diff.std(ddof=1)))
t4 = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
t4["p_holm"] = [min(1.0, (len(t4) - i) * p) for i, p in enumerate(t4.p)]
print("TABLE IV (Wilcoxon vs EGSO-LFGOA over 12 per-dataset means)\n", t4.round(3).to_string(), "\n")

M = per_ds["mcc"].unstack()
rho = [stats.spearmanr(F[c], M[c])[0] for c in F.columns]
print(f"Per-dataset Spearman(F1 rank, MCC rank): {min(rho):.2f}-{max(rho):.2f}\n")

ff = pd.concat([pd.read_csv(f) for f in glob.glob("outputs/metrics/feature_frequency_*.csv")])
print("Mean selection rate across datasets\n",
      ff.groupby("feature").selection_rate.mean().sort_values(ascending=False).head(6).round(2))
