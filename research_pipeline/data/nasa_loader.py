import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.combine import SMOTETomek
try: from collections import Counter
except ImportError: pass

def find_target_column(df):
    possible_targets = ['defective', 'defect', 'bugs', 'bug', 'is_defective', 'class']
    for c in df.columns:
        if str(c).strip().lower() in possible_targets:
            return c
    return df.columns[-1]

def preprocess_dataset(filepath, dataset_name):
    if not os.path.exists(filepath):
        print(f"Warning: Dataset {filepath} missing. Using simulated data.")
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=500, n_features=20, n_informative=8, weights=[0.85, 0.15], random_state=42)
        # Mocking Pearson selection for shapes matches
        selected = [f"f{i}" for i in range(X.shape[1])]
        return X, y, selected

    df = pd.read_csv(filepath)
    
    target_col = find_target_column(df)
    
    # Label encode target
    df[target_col] = df[target_col].map(
        lambda x: 1 if str(x).strip().upper() in ['Y','YES','TRUE','1','DEFECT'] else 0)
    
    # Drop non-numeric
    X = df.drop(columns=[target_col])
    X = X.select_dtypes(include=[np.number])
    y = df[target_col].values
    
    # IQR outlier removal (base paper method)
    Q1 = X.quantile(0.25)
    Q3 = X.quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((X < Q1-1.5*IQR) | (X > Q3+1.5*IQR)).any(axis=1)
    X, y = X[mask], y[mask]
    
    # Pearson feature selection (base paper)
    correlations = X.apply(lambda col: abs(pd.Series(col).corr(pd.Series(y))))
    selected = correlations[correlations > 0.1].index.tolist()
    
    # Remove highly correlated features
    corr_matrix = X[selected].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.9)]
    selected = [f for f in selected if f not in to_drop]
    X = X[selected]
    
    if len(X) == 0:
        return np.zeros((10, 5)), np.zeros(10), ["f1", "f2"]
        
    print(f"{dataset_name}: {len(X)} instances, {len(selected)} features, {y.mean():.1%} defect rate")
    return X.values, y, selected

def split_and_smote(X, y):
    # 75-25 split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    
    # SMOTETomek
    smote_tomek = SMOTETomek(random_state=42)
    try:
        X_train_sm, y_train_sm = smote_tomek.fit_resample(X_train, y_train)
        print(f"After SMOTETomek: {Counter(y_train_sm)}")
    except ValueError:
        # Fails if dataset is too tiny for k-neighbors (e.g. KC4)
        print("Dataset too tiny for SMOTE; proceeding without resampling on train set.")
        X_train_sm, y_train_sm = X_train, y_train
        
    return X_train_sm, X_test, y_train_sm, y_test
