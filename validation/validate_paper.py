"""Validate every factual claim in main.tex against the original code base.
Usage: python validate_paper.py <repo_root> <main.tex> [ablation_folds.csv]"""
import sys, re, glob, json
import numpy as np, pandas as pd
from scipy import stats
ROOT, TEX = sys.argv[1], sys.argv[2]
ABL = sys.argv[3] if len(sys.argv) > 3 else None
SWF = sys.argv[4] if len(sys.argv) > 4 else None
tex = open(TEX, encoding="utf8").read()
flat = re.sub(r"\s+", " ", tex)
code = {f: open(f"{ROOT}/research_pipeline/{f}", encoding="utf8").read()
        for f in ["egso_optimizer.py", "main_pipeline.py", "ensemble_model.py", "data_loader.py", "baselines.py", "explainability.py"]}
camp = open(f"{ROOT}/tools/run_campaign.sh").read()
res = []
def check(section, claim, ok, detail=""):
    res.append((section, claim, "PASS" if ok else "FAIL", detail))
def intex(s): return s in flat
def rowof(seg, nm, proposed=None):
    for l in seg.split("\\\\"):
        t = l.replace("\\midrule", "").replace("\\hline", "").replace("\\textbf{", "").strip()
        if t.startswith(nm) and (len(t) == len(nm) or not t[len(nm)].isalnum() and t[len(nm)] != "-"):
            if proposed is None or (("proposed" in t) == proposed): return l
    return None

# ---------- data
main = pd.read_csv(f"{ROOT}/outputs/metrics/full_results_per_run.csv")
gf = pd.read_csv(f"{ROOT}/outputs_gfgoa/metrics/full_results_per_run.csv")
main_orig = main.copy()
if SWF:
    swf = pd.read_csv(SWF).drop_duplicates(["run", "dataset", "fold", "model"], keep="last")
    main = pd.concat([main[~main.model.isin(swf.model.unique())], swf[main.columns.intersection(swf.columns)]])
sw = ["HSoMLSDP_LFGOA_ABC_XGB", "HSoMLSDP_GFGOA_ABC_XGB", "Standalone_ABC_XGB", "Standalone_GOA_XGB"]
d = pd.concat([main, gf.assign(model="EHSO_GFGOA")])
cols = ["accuracy", "precision_defect", "recall_defect", "f1_defect", "mcc", "auc_roc", "g_mean"]
pdm = d.groupby(["model", "dataset"])[cols].mean()
F = pdm["f1_defect"].unstack(); R = F.rank(ascending=False, axis=0).mean(axis=1); T2 = pdm.groupby("model").mean()
sd = d.groupby(["model", "dataset"]).f1_defect.std(ddof=1).unstack()
name = {"EHSO_LFGOA": "EGSO-LFGOA", "EHSO_GFGOA": "EGSO-GFGOA", "HSoMLSDP_LFGOA_ABC_XGB": "HSoMLSDP-LFGOA", "HSoMLSDP_GFGOA_ABC_XGB": "HSoMLSDP-GFGOA",
        "Standalone_ABC_XGB": "ABC", "Standalone_GOA_XGB": "GOA", "RandomForest": "Random Forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM",
        "CatBoost": "CatBoost", "SVM": "SVM", "DNN": "DNN"}

# ---------- Table I
c = pd.read_csv(f"{ROOT}/outputs/metrics/dataset_characteristics.csv")
for r in c.itertuples():
    row = f"{r.dataset} & {r.raw_instances} & {r.instances} & {r.features} & {r.defective} & {r.defect_rate:.1f}\\% & {r.imbalance_ratio:.1f}:1"
    check("Table I", r.dataset, intex(row))
check("Text IV-A", "defect rates 1.6% (PC2) to 50.4% (KC4)", round(c.defect_rate.min(), 1) == 1.6 and round(c.defect_rate.max(), 1) == 50.4 and intex("1.6\\% (PC2) to 50.4\\% (KC4)"))
check("Text III-B", "imbalance up to 60.1:1", round(c.imbalance_ratio.max(), 1) == 60.1 and intex("up to 60.1:1"))

# ---------- Table II (single-column layout: short names, leading zeros omitted)
short = {"EHSO_LFGOA": "EGSO-L$^*$", "EHSO_GFGOA": "EGSO-G", "HSoMLSDP_LFGOA_ABC_XGB": "HSoML-L", "HSoMLSDP_GFGOA_ABC_XGB": "HSoML-G",
         "Standalone_ABC_XGB": "ABC", "Standalone_GOA_XGB": "GOA", "RandomForest": "RF", "XGBoost": "XGB", "LightGBM": "LGBM",
         "CatBoost": "CatB", "SVM": "SVM", "DNN": "DNN"}
def rowsof(seg, nm):
    out = []
    for l in seg.split("\\\\"):
        t = l.replace("\\midrule", "").replace("\\hline", "").replace("\\textbf{", "").replace("}", "").strip()
        k = nm.replace("}", "")
        if t.startswith(k) and (len(t) == len(k) or t[len(k)] in " &$"): out.append(l)
    return " ".join(out) if out else None
ref = F.loc["EHSO_LFGOA"]
seg = flat[flat.find("label{tab:overall}"):flat.find("label{tab:perdataset}")]
for m in name:
    r = T2.loc[m]; vals = [f"{r[k]:.3f}"[1:] for k in cols] + [f"{R[m]:.2f}"]
    if m != "EHSO_LFGOA": vals.append(f"{stats.wilcoxon(ref, F.loc[m]).pvalue:.3f}"[1:])
    l0 = rowsof(seg, short[m]); ok = l0 is not None and all(x in l0 for x in vals)
    check("Table II", name[m], ok, " ".join(vals))
# ---------- Table III (two panels of six datasets)
seg3 = flat[flat.find("label{tab:perdataset}"):flat.find("Per-Dataset Results")]
for m in name:
    l0 = rowsof(seg3, short[m])
    want = [f"{F.loc[m, ds]:.2f}$\\pm${sd.loc[m, ds]:.2f}" for ds in F.columns]
    check("Table III", name[m], l0 is not None and all(w in l0 for w in want))
# ---------- Friedman / CD
chi = stats.friedmanchisquare(*[F.loc[m].values for m in F.index]); k, n = F.shape
cd = 3.268 * np.sqrt(k * (k + 1) / (6 * n))
check("Sec V-C", f"Friedman chi2={chi.statistic:.2f}", intex(f"\\chi^2={chi.statistic:.2f}"))
mant, ex = f"{chi.pvalue:.1e}".split("e"); check("Sec V-C", f"Friedman p={chi.pvalue:.1e}", intex(f"p={mant}\\times10^{{{int(ex)}}}"))
check("Sec V-C / Fig 1", f"CD={cd:.3f}", intex(f"CD $={cd:.3f}"))
sep = sorted((name[a], name[b]) for a in R.index for b in R.index if R[b] - R[a] > cd)
check("Sec V-C", f"Nemenyi-separated pairs {sep}", sep == [("CatBoost", "ABC"), ("Random Forest", "ABC")] and intex("only pairs the Nemenyi test separates are CatBoost and Random Forest versus standalone ABC (9.25)"))
check("Sec V-C", "ranks EGSO 5.08, CatBoost 3.92, RF 4.08", [f"{R[x]:.2f}" for x in ["EHSO_LFGOA", "CatBoost", "RandomForest"]] == ["5.08", "3.92", "4.08"] and intex("EGSO-LFGOA (5.08)"))
# ---------- Table IV + text
seg4 = flat[flat.find("label{tab:wilcoxon}"):flat.find("Component Ablation")]
P = {m: stats.wilcoxon(ref, F.loc[m]).pvalue for m in name if m != "EHSO_LFGOA"}
comps = [m for m in P if m != "EHSO_GFGOA"]; srt = sorted(comps, key=P.get); holm = {}; run = 0
for i, m in enumerate(srt): run = max(run, min(1, (len(srt) - i) * P[m])); holm[m] = run
for m in comps:
    w = stats.wilcoxon(ref, F.loc[m]); diff = ref - F.loc[m]; dz = diff.mean() / diff.std(ddof=1)
    l0 = rowof(seg4, name[m]); ln = [l0] if l0 else []
    want = [f"{F.loc[m].mean():.3f}", f"{abs(ref.mean()-F.loc[m].mean()):.3f}", f"& {w.statistic:.0f} &", f"{w.pvalue:.3f}", f"{holm[m]:.3f}", f"{abs(dz):.2f}"]
    check("Table IV", name[m], bool(ln) and all(x in ln[0] for x in want), " ".join(want))
check("Sec V-C", "RF W=28 p=0.424 dz=-0.31", intex("$W=28$, $p=0.424$, $d_z=-0.31$"))
check("Sec V-C", "ABC W=4 p=0.003 Holm 0.034 dz 0.90", intex("$W=4$, $p=0.003$, $p_{\\text{Holm}}=0.034$, $d_z=0.90$") and f"{holm['Standalone_ABC_XGB']:.3f}" == "0.034")
check("Sec V-C", "HSoMLSDP-LFGOA p=0.021, HSoMLSDP-GFGOA p=0.052, not Holm-sig", f"{P['HSoMLSDP_LFGOA_ABC_XGB']:.3f}" == "0.021" and f"{P['HSoMLSDP_GFGOA_ABC_XGB']:.3f}" == "0.052" and holm['HSoMLSDP_LFGOA_ABC_XGB'] > 0.05)
if SWF:
    old = main_orig.groupby(["model", "dataset"]).f1_defect.mean().unstack().mean(axis=1)
    new = F.mean(axis=1)
    check("IV-B", "leakage: ABC 0.387->0.356, HSoMLSDP-LFGOA 0.390->0.368, max inflation 0.031",
          [f"{old['Standalone_ABC_XGB']:.3f}", f"{new['Standalone_ABC_XGB']:.3f}", f"{old['HSoMLSDP_LFGOA_ABC_XGB']:.3f}", f"{new['HSoMLSDP_LFGOA_ABC_XGB']:.3f}"] == ["0.387", "0.356", "0.390", "0.368"]
          and f"{(old[sw] - new[sw]).max():.3f}" == "0.031" and intex("up to 0.031"))
    check("IV-B", "clean re-run: 120 folds per swarm baseline", swf.groupby("model").size().eq(120).all())
check("Sec V-C", "SVM W=11 p=0.027, not Holm-significant", intex("SVM ($p=0.027$)") and holm["SVM"] > 0.05)
check("Sec V-C", "CatBoost p=0.204", intex("CatBoost ($p=0.204$)"))
check("Sec V-C", "EGSO-LFGOA vs GFGOA p=0.970", intex("($p=0.970$)") and f"{P['EHSO_GFGOA']:.3f}" == "0.970")
check("Abstract/V-A", "mean F1 0.384, MCC 0.268, AUC 0.760, rank 5.08 (third)", all(intex(s) for s in ["F1 0.384", "MCC 0.268", "AUC 0.760", "rank 5.08 (third of 12)"]) and list(R.sort_values().index).index("EHSO_LFGOA") == 2)
check("V-A", "three methods have higher mean F1 (RF, CatBoost, EGSO-GFGOA)", sorted(F.index[F.mean(axis=1) > ref.mean()]) == ["CatBoost", "EHSO_GFGOA", "RandomForest"])
check("V-A", "RF strongest at 0.393", F.mean(axis=1).idxmax() == "RandomForest" and intex("Random Forest (0.393)"))
best = (F.loc["EHSO_LFGOA"] >= F.max(axis=0) - 1e-12)
bestds = list(F.columns[F.loc["EHSO_LFGOA"] > F.drop("EHSO_LFGOA").max(axis=0)]); check("V-A", f"EGSO best on {bestds}", bestds == ["PC3"] and intex("highest F1 on one dataset (PC3)"))
sw = ["HSoMLSDP_LFGOA_ABC_XGB", "HSoMLSDP_GFGOA_ABC_XGB", "Standalone_ABC_XGB", "Standalone_GOA_XGB"]
check("V-A", "highest mean F1 of all swarm methods", ref.mean() > F.loc[sw].mean(axis=1).max())
# ---------- MCC
M = pdm["mcc"].unstack(); rho = [stats.spearmanr(F[x], M[x])[0] for x in F.columns]
check("V-B", f"Spearman rho {min(rho):.2f}-{max(rho):.2f}", intex(f"between {min(rho):.2f} and {max(rho):.2f}"))
check("V-B", "PC3 MCC EGSO 0.33, RF 0.33, HSoMLSDP-LFGOA 0.30", [f"{M.loc[m,'PC3']:.2f}" for m in ["EHSO_LFGOA", "RandomForest", "HSoMLSDP_LFGOA_ABC_XGB"]] == ["0.33", "0.33", "0.30"])
# ---------- protocol (logs)
check("IV-A", "2 seeds x 5 folds = 120 test folds for main campaign", main.groupby("model").size().eq(120).all() and sorted(main.run.unique()) == [0, 1])
check("IV-A", "EGSO-GFGOA single seed (60 folds)", len(gf) == 60 and gf.run.nunique() == 1)
check("IV-A", "seeds 42 and 43 (base 42 + run)", "--base-seed 42" in camp and "int(args.base_seed) + int(run)" in code["main_pipeline.py"])
check("IV-A", "20 particles x 20 iterations", "--n-particles 20 --max-iter-egso 20" in camp)
check("IV-A", "SMOTE (not SMOTETomek) in campaign", "--imbalance-strategy smote" in camp)
check("IV-A", "relevance filter |r|<=0.1, redundancy |r|>0.95", "--pearson-threshold 0.1 --collinearity-threshold 0.95" in camp)
check("IV-A", "search subsample 3000 rows, search_cv 3", "--search-subsample 3000 --search-cv 3" in camp)
check("IV-A", "75/25 inner split", "default=0.25" in code["main_pipeline.py"])
check("IV-A", "IQR outlier removal on inner train", "apply_iqr_outlier_removal=True" in code["main_pipeline.py"])
check("IV-A", "dup removal + median imputation before CV", "drop_duplicates()" in code["data_loader.py"] and 'SimpleImputer(strategy="median")' in code["data_loader.py"])
check("IV-A", "threshold from inner validation", "_threshold_from_validation" in code["main_pipeline.py"])
check("III-C", "OOF stack: 3 folds search, 5 final; logistic meta", "cv=5" in code["main_pipeline.py"] and "LogisticRegression" in code["ensemble_model.py"])
check("III-B", "fitness 0.4/0.3/0.3, lambda 0.15", "--egso-weights 0.4,0.3,0.3" in camp and "--lambda-interp 0.15" in camp)
check("III-B", "H(S)=sum w^2 of SHAP weights", "np.dot(w_active, w_active)" in code["egso_optimizer.py"])
check("III-B", "SHAP from XGBoost base learner first", '("xgb", "rf", "mlp", "dt")' in code["explainability.py"])
check("III-C", "Levy jump when displacement < epsilon", "np.linalg.norm(disp) < self.epsilon" in code["egso_optimizer.py"])
check("III-C", "GFGOA exponentially decaying gravity", "np.exp(-0.01 * it)" in code["egso_optimizer.py"])
check("III-A", "mask threshold 0.5 + random repair", "> 0.5).astype(int)" in code["egso_optimizer.py"] and "mask[rng.randint(0, n_features)] = 1" in code["egso_optimizer.py"])
bounds = re.findall(r'(RF|XGB|DT)_BOUNDS = (\{.*?\})', code["egso_optimizer.py"])
B = {k: eval(v) for k, v in bounds}
want_txt = [f"n\\_estimators $\\in[{B['RF']['n_estimators'][0]},{B['RF']['n_estimators'][1]}]$", f"max\\_depth $\\in[{B['RF']['max_depth'][0]},{B['RF']['max_depth'][1]}]$",
            f"max\\_depth $\\in[{B['XGB']['max_depth'][0]},{B['XGB']['max_depth'][1]}]$", f"subsample $\\in[{B['XGB']['subsample'][0]},{B['XGB']['subsample'][1]}]$",
            f"min\\_samples\\_leaf $\\in[{B['DT']['min_samples_leaf'][0]},{B['DT']['min_samples_leaf'][1]}]$"]
check("III-A", f"hyperparameter ranges = code {B}", all(w in flat for w in want_txt))
check("IV-B", "dagger baselines: 5 particles x 5 iterations", "n_particles=5" in code["baselines.py"] and "max_iter=5," in code["main_pipeline.py"])
# ---------- runtime / stability / grid / features / figures
rt = pd.read_csv(f"{ROOT}/outputs/paper_tables/t10_runtime.csv").set_index("Method")["Mean per fold (s)"]
check("V-F", "138.8 s vs HSoMLSDP-LFGOA 4.9 s (28x), XGBoost 0.2 s", rt["EHSO_LFGOA"] == 138.8 and rt["HSoMLSDP_LFGOA_ABC_XGB"] == 4.9 and rt["XGBoost"] == 0.2 and round(138.8 / 4.9) == 28)
st = pd.read_csv(f"{ROOT}/outputs/paper_tables/t11_stability.csv").set_index("Algorithm").loc["EHSO_LFGOA"]
meta = json.load(open(f"{ROOT}/outputs/stability/stability_CM1_meta.json"))
check("V-E", "30 runs CM1: F1 0.335+-0.049, CV 0.145", st["Runs"] == 30 and st["F1 mean"] == 0.335 and st["F1 std"] == 0.049 and round(st["CV"], 3) == 0.145)
check("V-E", f"stability budget stated ({meta['n_particles']}x{meta['max_iter']})", intex(f"{meta['n_particles']}\\times{meta['max_iter']}"))
g = pd.read_csv(f"{ROOT}/outputs/paper_tables/t12_sensitivity.csv")
check("V-E", "grid 5-30 x 5-30, F1 0.26-0.40, 20x20 not best", g.Particles.min() == 5 and g.Particles.max() == 30 and round(g["F1 mean"].min(), 2) == 0.26 and round(g["F1 mean"].max(), 2) == 0.40)
ff = pd.concat([pd.read_csv(f) for f in glob.glob(f"{ROOT}/outputs/metrics/feature_frequency_*.csv")]).groupby("feature").selection_rate.mean()
top = ff.sort_values(ascending=False).head(4).round(2)
check("V-E", f"top features {dict(top)}", list(top.index) == ["CALL_PAIRS", "LOC_COMMENTS", "NUMBER_OF_LINES", "NUM_UNIQUE_OPERATORS"] and list((top * 100).round().astype(int)) == [61, 59, 57, 56])
sh = pd.read_csv(f"{ROOT}/outputs/shap/JM1/global_shap_values.csv").sort_values("mean_abs_shap", ascending=False)
check("Fig 3", "JM1 top-3 SHAP: Halstead level, design complexity, branch count", list(sh.feature[:3]) == ["HALSTEAD_LEVEL", "DESIGN_COMPLEXITY", "BRANCH_COUNT"])
conv = glob.glob(f"{ROOT}/outputs/logs/swarm/convergence_LFGOA_ABC_*.csv")
cm = np.array([pd.read_csv(f).fitness.values[:20] for f in conv]).mean(0)
check("Fig 2", f"60 convergence runs; still improving at iter 20 ({cm[-2]:.4f}->{cm[-1]:.4f})", len(conv) == 60 and cm[-1] > cm[-2])
# ---------- ablation
ab = pd.read_csv(f"{ROOT}/outputs/ablation/ablation_results.csv")
s = ab.groupby("step")[["f1_mean", "mcc_mean", "auc_mean"]].mean()
exp = {"S1_GOA_core": "0.379", "S3_LFGOA_ABC": "0.384", "S4_GFGOA_ABC": "0.381", "S7_lambda0_no_interp": "0.355", "S8_uniform_weights": "0.371"}
check("Table V", "per-variant F1 means = original ablation_results.csv", all(f"{s.loc[k,'f1_mean']:.3f}" == v for k, v in exp.items()))
check("Table V", "MCC/AUC means = original", [f"{s.loc['S3_LFGOA_ABC',x]:.3f}" for x in ["mcc_mean", "auc_mean"]] == ["0.231", "0.698"])
if ABL:
    a = pd.read_csv(ABL, dtype={"mask": str}).drop_duplicates(["step", "dataset", "fold"], keep="last")
    piv = a.pivot_table(index=["dataset", "fold"], columns="step", values=["f1", "n_sel", "H"])
    orig_ds = ab.set_index(["step", "dataset"]).f1_mean
    rerun_ds = a.groupby(["step", "dataset"]).f1.mean()
    check("Table V", "re-run reproduces original per-dataset F1 exactly", all(abs(rerun_ds[(st_, dsn)] - orig_ds[(st0, dsn)]) < 1e-9
          for st_, st0 in [("S1_GOA_core", "S1_GOA_core"), ("S3_LFGOA_ABC", "S3_LFGOA_ABC"), ("S4_GFGOA_ABC", "S4_GFGOA_ABC"), ("S7_lambda0", "S7_lambda0_no_interp"), ("S8_uniform", "S8_uniform_weights")] for dsn in ["CM1", "KC1"]))
    p3 = a[a.step.isin(["S3_LFGOA_ABC", "S7_lambda0", "S8_uniform"])].pivot_table(index=["dataset", "fold"], columns="step", values=["f1", "n_sel", "H"]).dropna()
    S2, S4, S5 = [p3.xs(k, axis=1, level=1) for k in ["S3_LFGOA_ABC", "S7_lambda0", "S8_uniform"]]
    def wp(x, y):
        try: return stats.wilcoxon(x, y).pvalue
        except ValueError: return 1.0
    dsets = sorted({i[0] for i in p3.index})
    check("V-D", f"ablation: {len(p3)} paired folds on {dsets}", len(p3) == 18 and dsets == ["CM1", "KC1", "KC3", "KC4", "MC2", "MW1"])
    check("V-D", f"|S| {S2.n_sel.mean():.1f} vs {S4.n_sel.mean():.1f}, p={wp(S2.n_sel, S4.n_sel):.3f}", f"{S2.n_sel.mean():.1f}" == "8.7" and f"{S4.n_sel.mean():.1f}" == "10.8" and round(wp(S2.n_sel, S4.n_sel), 2) == 0.03 and intex("$|S|=8.7$ vs.\\ $10.8$, $p=0.03$"))
    check("V-D", f"H(S) {S2.H.mean():.3f} vs {S4.H.mean():.3f}, p={wp(S2.H, S4.H):.3f}", f"{S2.H.mean():.3f}" == "0.262" and f"{S4.H.mean():.3f}" == "0.187" and round(wp(S2.H, S4.H), 3) == 0.009 and intex("$H(S)=0.262$ vs.\\ $0.187$, $p=0.009$"))
    check("V-D", f"F1 {S2.f1.mean():.3f} vs {S4.f1.mean():.3f}, p={wp(S2.f1, S4.f1):.2f}; W/T/L 5/8/5", f"{S2.f1.mean():.3f}" == "0.434" and f"{S4.f1.mean():.3f}" == "0.424" and round(wp(S2.f1, S4.f1), 2) == 0.33 and [(S2.f1 > S4.f1).sum(), (S2.f1 == S4.f1).sum(), (S2.f1 < S4.f1).sum()] == [5, 8, 5])
    check("V-D", "subset size changed in 9/18 folds, smaller in 8", (S2.n_sel != S4.n_sel).sum() == 9 and (S2.n_sel < S4.n_sel).sum() == 8)
    check("V-D", "S5 vs S2: p F1=1.00, |S|=0.61, H=0.44", [round(wp(S2.f1, S5.f1), 2), round(wp(S2.n_sel, S5.n_sel), 2), round(wp(S2.H, S5.H), 2)] == [1.00, 0.61, 0.44])
    two = a[a.dataset.isin(["CM1", "KC1"])].pivot_table(index=["dataset", "fold"], columns="step", values="f1")
    check("V-D", "S1 0.379 (p=1.00), S3 0.381 (p=0.75) on CM1/KC1", [f"{two['S1_GOA_core'].mean():.3f}", f"{two['S4_GFGOA_ABC'].mean():.3f}"] == ["0.379", "0.381"] and [round(wp(two['S3_LFGOA_ABC'], two[k]), 2) for k in ["S1_GOA_core", "S4_GFGOA_ABC"]] == [1.00, 0.75])
EQ = sys.argv[5] if len(sys.argv) > 5 else None
if EQ:
    e = pd.read_csv(EQ).drop_duplicates(["run", "dataset", "fold"], keep="last")
    eg = main_orig[(main_orig.model == "EHSO_LFGOA") & (main_orig.run == 0)]
    mm = e.merge(eg, on=["dataset", "fold"], suffixes=("_hs", "_eg"))
    pe = stats.wilcoxon(mm.f1_defect_eg, mm.f1_defect_hs).pvalue
    check("IV-B", f"equal budget: {len(mm)} folds, {mm.dataset.nunique()} datasets, EGSO {mm.f1_defect_eg.mean():.3f} vs HSoMLSDP-20x20 {mm.f1_defect_hs.mean():.3f}, p={pe:.2f}",
          len(mm) == 55 and mm.dataset.nunique() == 11 and "JM1" not in set(mm.dataset) and f"{mm.f1_defect_eg.mean():.3f}" == "0.379" and f"{mm.f1_defect_hs.mean():.3f}" == "0.374" and round(pe, 2) == 0.76
          and [(mm.f1_defect_eg > mm.f1_defect_hs).sum(), (mm.f1_defect_eg < mm.f1_defect_hs).sum(), (mm.f1_defect_eg == mm.f1_defect_hs).sum()] == [26, 26, 3] and intex("($p=0.76$; 26 wins, 26 losses, 3 ties)"))
# ---------- additional code-level checks
eo=code["egso_optimizer.py"]; mp=code["main_pipeline.py"]; dl=code["data_loader.py"]
ev=open(f"{ROOT}/research_pipeline/evaluation/__init__.py",encoding="utf8").read()
check("III-A", "9 hyperparameter dims + d mask dims", sum(len(x) for x in B.values()) == 9 and intex("[0,1]^{9+d}"))
check("III-C", "synchronous updates", "synchronous updates" in eo)
check("III-C", "ABC: one random dimension, greedy acceptance", "j = self.rng.randint(0, self.dim)" in eo and "if f >= fitness[i]:" in eo)
check("III-B", "fitness trains on inner train, scores and explains on inner validation", "SHAP on the validation rows" in eo)
check("IV-A", "relevance filter drops |r|<=thr; redundancy drops less label-relevant", "np.abs(label_corr) > float(relevance_threshold)" in dl and "weaker = keep_idx[b] if abs(label_corr[keep_idx[a]]) >= abs(label_corr[keep_idx[b]])" in dl)
check("IV-A", "IQR bounds from majority rows only, minority kept", "IQR bounds from **majority (non-defective) rows only**" in dl)
check("IV-A", "threshold: F1-optimal on inner validation, never test", "F1-optimal threshold on the inner validation split (never the test fold)" in mp)
check("Results", "F1 is defect class (pos_label=1)", '"f1_defect": float(f1_score(y_true, y_pred, pos_label=1' in ev)
check("V-E", "selection rates mapped back to original metric space", "selected[kept[: len(local)]] = local[: len(kept)]" in mp)
check("Fig 2", "convergence log name has no run index (one seed survives)", 'base = f"{algo_name}_{safe_ds}_fold{int(fold_idx)}"' in eo)

check("III-B", "SHAP in fitness on up to 64 validation rows", "SHAP_MAX_ROWS = 64" in eo and intex("up to 64 inner-validation rows"))
check("III-B", "fitness uses default 0.5 threshold (predict_ensemble), final model tuned threshold", "y_pred = predict_ensemble(model, X_va)" in eo and intex("default 0.5 decision threshold"))
check("VI", "silent uniform-weight fallback when SHAP fails", "w_active = uniform" in eo and intex("silently substitutes uniform weights"))
# ---------- report
df = pd.DataFrame(res, columns=["Section", "Claim", "Result", "Detail"])
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 95)
print(df[["Section", "Claim", "Result"]].to_string(index=False))
print(f"\n{(df.Result=='PASS').sum()} PASS / {(df.Result=='FAIL').sum()} FAIL of {len(df)} checks")
