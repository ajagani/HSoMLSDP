"""Table V from fold-level lean-ablation logs (outputs/ablation/ablation_folds.csv)."""
import sys
import numpy as np, pandas as pd
from scipy import stats
f = sys.argv[1] if len(sys.argv) > 1 else "outputs/ablation/ablation_folds.csv"
d = pd.read_csv(f, dtype={"mask": str}).drop_duplicates(["step", "dataset", "fold"], keep="last")
d["key"] = d.dataset + d.fold.astype(str)
ref = d[d.step == "S3_LFGOA_ABC"].set_index("key")
rows = []
for step, g in d.groupby("step", sort=False):
    g = g.set_index("key"); common = ref.index.intersection(g.index); g = g.loc[common]; refc = ref.loc[common]
    r = dict(step=step, n=len(g))
    for c in ["f1", "mcc", "auc", "n_sel", "H"]:
        r[c] = f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}"
    if step != "S3_LFGOA_ABC":
        try:
            r["p_f1_vs_S3"] = stats.wilcoxon(refc.f1, g.f1).pvalue
        except ValueError:
            r["p_f1_vs_S3"] = 1.0
        r["p_nsel_vs_S3"] = stats.wilcoxon(refc.n_sel, g.n_sel).pvalue if (refc.n_sel != g.n_sel).any() else 1.0
        jac = [len(set(np.flatnonzero(np.array(list(a)) == "1")) & set(np.flatnonzero(np.array(list(b)) == "1"))) /
               max(1, len(set(np.flatnonzero(np.array(list(a)) == "1")) | set(np.flatnonzero(np.array(list(b)) == "1"))))
               for a, b in zip(refc["mask"], g["mask"])]
        r["jaccard_vs_S3"] = f"{np.mean(jac):.2f} ± {np.std(jac, ddof=1):.2f}"
    rows.append(r)
print(pd.DataFrame(rows).to_string(index=False))
print("\nPer-dataset F1 means\n", d.groupby(["step", "dataset"]).f1.mean().unstack().round(4))
