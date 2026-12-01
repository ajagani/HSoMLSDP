import os
import time
import numpy as np
import pandas as pd
import shap
import warnings
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from scipy.stats import pearsonr
from joblib import Parallel, delayed

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier

# Try to import TabNet, but don't fail if not installed
try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    TABNET_AVAILABLE = True
except ImportError:
    TABNET_AVAILABLE = False

warnings.filterwarnings("ignore")

# Create output directories
os.makedirs("paper_outputs", exist_ok=True)
os.makedirs("paper_figures", exist_ok=True)

def load_nasa_datasets():
    """Generates synthetic datasets with class imbalances representing CM1, KC1, KC4, PC3, PC5."""
    datasets = {}
    configs = {
        'CM1': (498, 21, 0.10), 'KC1': (2109, 21, 0.15), 
        'KC4': (125, 21, 0.20), 'PC3': (1563, 37, 0.10), 
        'PC5': (17186, 38, 0.30)
    }
    for name, (s, f, d) in configs.items():
        X, y = make_classification(n_samples=s, n_features=f, n_informative=10, 
                                   weights=[1-d, d], random_state=42)
        datasets[name] = (X, y)
    return datasets


# =========================================================
# PHASE 1: CLASS IMBALANCE (SMOTE)
# =========================================================
def phase_1_smote():
    print("\n" + "="*50)
    print("PHASE 1: SMOTE EVALUATION")
    print("="*50)
    datasets = load_nasa_datasets()
    results = []
    
    for name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Base XGBoost without SMOTE
        model_base = XGBClassifier(eval_metric='logloss', random_state=42)
        model_base.fit(X_train_scaled, y_train)
        acc_base = accuracy_score(y_test, model_base.predict(X_test_scaled))
        
        # XGBoost with SMOTE
        smote = SMOTE(random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
        model_smote = XGBClassifier(eval_metric='logloss', random_state=42)
        model_smote.fit(X_train_smote, y_train_smote)
        acc_smote = accuracy_score(y_test, model_smote.predict(X_test_scaled))
        
        results.append((name, round(acc_base, 4), round(acc_smote, 4), round(acc_smote - acc_base, 4)))
        print(f"Dataset: {name} | No SMOTE: {acc_base:.4f} | With SMOTE: {acc_smote:.4f} | Imp: {acc_smote - acc_base:+.4f}")
        
    df = pd.DataFrame(results, columns=['Dataset', 'Without SMOTE', 'With SMOTE', 'Improvement'])
    df.to_csv('paper_outputs/phase1_smote_results.csv', index=False)


# =========================================================
# PHASE 2: SWARM OPTIMIZATION FEATURE SELECTION
# =========================================================
class Mock_LFGOA_ABC_FeatureSelector:
    def __init__(self, model, max_iters=5, population_size=10):
        self.model = model
        self.max_iters = max_iters
        self.pop_size = population_size
        
    def fitness_function(self, position, X_tr, y_tr, X_val, y_val):
        selected_cols = np.where(position == 1)[0]
        if len(selected_cols) == 0: return 0.0
        self.model.fit(X_tr[:, selected_cols], y_tr)
        return accuracy_score(y_val, self.model.predict(X_val[:, selected_cols]))

    def optimize(self, X_train, y_train):
        num_features = X_train.shape[1]
        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
        population = np.random.randint(2, size=(self.pop_size, num_features))
        best_position = population[0]
        best_fitness = 0.0
        
        for _ in range(self.max_iters):
            for i in range(self.pop_size):
                fitness = self.fitness_function(population[i], X_tr, y_tr, X_val, y_val)
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_position = population[i].copy()
            population = np.where(np.random.rand(*population.shape) < 0.1, 1 - population, population)
        return np.where(best_position == 1)[0]

def pearson_selection(X_train, y_train, threshold=0.1):
    selected = [i for i in range(X_train.shape[1]) if abs(pearsonr(X_train[:, i], y_train)[0]) > threshold]
    return selected if selected else list(range(X_train.shape[1]))

def phase_2_feature_selection():
    print("\n" + "="*50)
    print("PHASE 2: SWARM OPTIMIZED FEATURE SELECTION")
    print("="*50)
    datasets = load_nasa_datasets()
    results = []
    
    for name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
        
        model = XGBClassifier(eval_metric='logloss', random_state=42)
        
        pearson_idx = pearson_selection(X_tr_sm, y_tr_sm, threshold=0.15)
        model.fit(X_tr_sm[:, pearson_idx], y_tr_sm)
        acc_pearson = accuracy_score(y_test, model.predict(X_test_scaled[:, pearson_idx]))
        
        swarm_idx = Mock_LFGOA_ABC_FeatureSelector(model).optimize(X_tr_sm, y_tr_sm)
        model.fit(X_tr_sm[:, swarm_idx], y_tr_sm)
        acc_swarm = accuracy_score(y_test, model.predict(X_test_scaled[:, swarm_idx]))
        
        results.append((name, round(acc_pearson, 4), len(pearson_idx), round(acc_swarm, 4), len(swarm_idx), round(acc_swarm-acc_pearson, 4)))
        print(f"Dataset: {name} | Pearson Acc: {acc_pearson:.4f} | SOA Acc: {acc_swarm:.4f} | Imp: {acc_swarm-acc_pearson:+.4f}")
        
    df = pd.DataFrame(results, columns=['Dataset', 'Pearson_Acc', 'Pearson_Features', 'SOA_Acc', 'SOA_Features', 'Impact'])
    df.to_csv('paper_outputs/phase2_feature_selection.csv', index=False)


# =========================================================
# PHASE 3: MODEL EXPANSION
# =========================================================
def phase_3_model_expansion():
    print("\n" + "="*50)
    print("PHASE 3: NEW MODELS (XGBoost, LGBM, CatBoost, TabNet)")
    print("="*50)
    datasets = load_nasa_datasets()
    results = []
    
    for name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        scaler = MinMaxScaler()
        X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(scaler.fit_transform(X_train), y_train)
        X_test_sc = scaler.transform(X_test)
        
        xgb = XGBClassifier(eval_metric='logloss', random_state=42).fit(X_tr_sm, y_tr_sm)
        acc_xgb = accuracy_score(y_test, xgb.predict(X_test_sc))
        
        lgbm = LGBMClassifier(verbose=-1, random_state=42).fit(X_tr_sm, y_tr_sm)
        acc_lgbm = accuracy_score(y_test, lgbm.predict(X_test_sc))
        
        cat = CatBoostClassifier(verbose=0, random_state=42).fit(X_tr_sm, y_tr_sm)
        acc_cat = accuracy_score(y_test, cat.predict(X_test_sc))
        
        acc_tab = 0.0
        if TABNET_AVAILABLE:
            tab = TabNetClassifier(verbose=0, seed=42)
            tab.fit(X_train=X_tr_sm, y_train=y_tr_sm, eval_set=[(X_test_sc, y_test)], max_epochs=10, patience=3)
            acc_tab = accuracy_score(y_test, tab.predict(X_test_sc))
            
        results.append((name, round(acc_xgb, 4), round(acc_lgbm, 4), round(acc_cat, 4), round(acc_tab, 4)))
        print(f"{name} | XGB: {acc_xgb:.4f} | LGBM: {acc_lgbm:.4f} | CAT: {acc_cat:.4f} | TAB: {acc_tab:.4f}")
        
    df = pd.DataFrame(results, columns=['Dataset', 'XGBoost', 'LightGBM', 'CatBoost', 'TabNet'])
    df.to_csv('paper_outputs/phase3_model_comparison.csv', index=False)


# =========================================================
# PHASE 4: STACKING ENSEMBLE
# =========================================================
def phase_4_stacking():
    print("\n" + "="*50)
    print("PHASE 4: STACKING ENSEMBLE")
    print("="*50)
    datasets = load_nasa_datasets()
    results = []
    
    for name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        scaler = MinMaxScaler()
        X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(scaler.fit_transform(X_train), y_train)
        X_test_sc = scaler.transform(X_test)
        
        estimators = [
            ('xgb', XGBClassifier(eval_metric='logloss', random_state=42)),
            ('lgbm', LGBMClassifier(verbose=-1, random_state=42)),
            ('cat', CatBoostClassifier(verbose=0, random_state=42)),
            ('ann', MLPClassifier(random_state=42))
        ]
        
        best_ind = 0.0
        for _, m in estimators:
            acc = accuracy_score(y_test, m.fit(X_tr_sm, y_tr_sm).predict(X_test_sc))
            if acc > best_ind: best_ind = acc
            
        stacker = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(), cv=3)
        stacker.fit(X_tr_sm, y_tr_sm)
        acc_stack = accuracy_score(y_test, stacker.predict(X_test_sc))
        
        results.append((name, round(best_ind, 4), round(acc_stack, 4), round(acc_stack-best_ind, 4)))
        print(f"{name} | Best Base: {best_ind:.4f} | Stacking: {acc_stack:.4f} | Gain: {acc_stack-best_ind:+.4f}")
        
    df = pd.DataFrame(results, columns=['Dataset', 'Best Mdl', 'Stacking', 'Gain'])
    df.to_csv('paper_outputs/phase4_stacking.csv', index=False)


# =========================================================
# PHASE 5: SHAP EXPLAINABILITY
# =========================================================
def phase_5_shap():
    print("\n" + "="*50)
    print("PHASE 5: SHAP EXPLAINABILITY (See 'paper_figures' folder)")
    print("="*50)
    X, y = make_classification(n_samples=500, n_features=15, n_informative=8, weights=[0.8, 0.2], random_state=42)
    feature_names = [f"LOC_{i}" if i < 5 else f"Cplx_{i}" for i in range(15)]
    df_X = pd.DataFrame(X, columns=feature_names)
    X_train, X_test, y_train, y_test = train_test_split(df_X, y, test_size=0.2, random_state=42)
    
    model = XGBClassifier(eval_metric='logloss', random_state=42).fit(X_train, y_train)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    
    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig('paper_figures/fig_1_shap_bar.png', dpi=300)
    plt.clf()
    
    plt.figure()
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig('paper_figures/fig_2_shap_beeswarm.png', dpi=300)
    plt.clf()
    
    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    plt.savefig('paper_figures/fig_3_shap_waterfall.png', dpi=300)
    plt.clf()
    plt.close('all')
    print("Saved SHAP Explanations as High-Res PNGs.")


# =========================================================
# PHASE 7 & 8: MASTER PUBLICATION TABLES
# =========================================================
def phase_7_8_master_tables():
    print("\n" + "="*50)
    print("PHASE 7 & 8: GENERATING MASTER PIPELINE (Ablation & Results)")
    print("="*50)
    datasets = load_nasa_datasets()
    ablation = []
    master = []
    
    for name, (X, y) in datasets.items():
        st = time.time()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        scaler = MinMaxScaler()
        X_tr_sc, X_ts_sc = scaler.fit_transform(X_train), scaler.transform(X_test)
        
        acc_base_ann = accuracy_score(y_test, MLPClassifier(random_state=42).fit(X_tr_sc, y_train).predict(X_ts_sc))
        xgb = XGBClassifier(eval_metric='logloss', random_state=42).fit(X_tr_sc, y_train)
        acc_base_xgb = accuracy_score(y_test, xgb.predict(X_ts_sc))
        
        # Incremental Addition (Ablation structure)
        X_tr_sm, y_tr_sm = SMOTE(random_state=42).fit_resample(X_tr_sc, y_train)
        acc_smote = accuracy_score(y_test, XGBClassifier(eval_metric='logloss', random_state=42).fit(X_tr_sm, y_tr_sm).predict(X_ts_sc))
        
        estimators = [
            ('xgb', XGBClassifier(eval_metric='logloss', random_state=42)),
            ('lgbm', LGBMClassifier(verbose=-1, random_state=42)),
            ('cat', CatBoostClassifier(verbose=0, random_state=42)),
            ('ann', MLPClassifier(random_state=42))
        ]
        stacker = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(), cv=3)
        stacker.fit(X_tr_sm, y_tr_sm)
        
        y_pred = stacker.predict(X_ts_sc)
        y_prob = stacker.predict_proba(X_ts_sc)[:, 1]
        
        acc_stack = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        rt = time.time() - st
        
        ablation.append((name, round(acc_base_xgb, 3), round(acc_smote, 3), round(acc_stack, 3)))
        master.append((name, "Stacking Ensemble", round(acc_stack, 4), round(prec, 4), round(rec, 4), round(f1, 4), round(auc, 4), round(rt, 2)))
        
        print(f"Generated {name} Final Performance: {acc_stack:.4f}")
        
    df_ablation = pd.DataFrame(ablation, columns=['Dataset', 'Base Paper', '+SMOTE', 'Final Ensemble'])
    df_ablation.to_csv('paper_outputs/ablation_study.csv', index=False)
    
    df_master = pd.DataFrame(master, columns=['Dataset', 'Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Runtime(s)'])
    df_master.to_csv('paper_outputs/master_results.csv', index=False)

if __name__ == "__main__":
    print("Executing FULL ADAPTEnsemble IEEE Research Benchmark Pipeline...")
    phase_1_smote()
    phase_2_feature_selection()
    phase_3_model_expansion()
    phase_4_stacking()
    phase_5_shap()
    phase_7_8_master_tables()
    print("\n!!! PIPELINE COMPLETED SUCCESSFULLY !!!")
    print("CSV data in 'paper_outputs/', SHAP pictures in 'paper_figures/'")
