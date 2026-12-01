"""Section IV-B equal-budget comparison: EGSO-LFGOA (campaign logs, seed 42) vs HSoMLSDP-LFGOA re-run at 20x20.
Run from the repository root:  python equal_budget_stats.py"""
import pandas as pd
from scipy import stats
e = pd.read_csv("outputs/hsomlsdp_equal_budget.csv").drop_duplicates(["run", "dataset", "fold"], keep="last")
o = pd.read_csv("outputs/metrics/full_results_per_run.csv")
o = o[(o.model == "EHSO_LFGOA") & (o.run == 0)]
m = e.merge(o, on=["dataset", "fold"], suffixes=("_hsomlsdp20", "_egso"))
w = stats.wilcoxon(m.f1_defect_egso, m.f1_defect_hsomlsdp20)
print(f"{len(m)} folds, {m.dataset.nunique()} datasets (JM1 excluded)")
print(f"EGSO-LFGOA F1 {m.f1_defect_egso.mean():.3f} | HSoMLSDP-LFGOA 20x20 F1 {m.f1_defect_hsomlsdp20.mean():.3f} | Wilcoxon p = {w.pvalue:.2f}")
print("wins/losses/ties:", (m.f1_defect_egso > m.f1_defect_hsomlsdp20).sum(), (m.f1_defect_egso < m.f1_defect_hsomlsdp20).sum(), (m.f1_defect_egso == m.f1_defect_hsomlsdp20).sum())
