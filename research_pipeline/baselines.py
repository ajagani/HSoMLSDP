"""
Baseline models for comparison: SVM, RF, XGBoost, LightGBM, CatBoost, DNN, BiLSTM,
and HSoMLSDP LFGOA-ABC-XGB, GFGOA-ABC-XGB.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier

RANDOM_STATE = 42


def _get_svm():
    return SVC(probability=True, random_state=RANDOM_STATE, kernel="rbf", C=1.0)


def _get_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE)


def _get_xgb(scale_pos_weight: float | None = None):
    kw = dict(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    if scale_pos_weight is not None and float(scale_pos_weight) > 0:
        kw["scale_pos_weight"] = float(scale_pos_weight)
    return XGBClassifier(**kw)


def _get_lightgbm():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE, verbose=-1)


def _get_catboost():
    import catboost as cb
    return cb.CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_state=RANDOM_STATE, verbose=0)


def _get_dnn(n_features: int):
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        random_state=RANDOM_STATE,
    )


def _get_bilstm(n_features: int):
    """Simple BiLSTM wrapper for tabular data (sequence of features)."""
    try:
        import torch
        import torch.nn as nn

        class BiLSTMTabular(nn.Module):
            def __init__(self, input_size, hidden=32, num_layers=1):
                super().__init__()
                self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True, bidirectional=True)
                self.fc = nn.Linear(hidden * 2, 2)

            def forward(self, x):
                out, _ = self.lstm(x)
                out = out[:, -1, :]
                return self.fc(out)

        class BiLSTMClassifier:
            def __init__(self):
                self.model = None
                self.scaler = None
                self.input_size = n_features

            def fit(self, X, y):
                from sklearn.preprocessing import StandardScaler
                self.scaler = StandardScaler()
                Xs = self.scaler.fit_transform(X)
                Xseq = torch.FloatTensor(Xs).unsqueeze(1)
                yt = torch.LongTensor(y)
                self.model = BiLSTMTabular(self.input_size)
                opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
                for _ in range(50):
                    self.model.train()
                    opt.zero_grad()
                    logits = self.model(Xseq)
                    loss = nn.CrossEntropyLoss()(logits, yt)
                    loss.backward()
                    opt.step()
                return self

            def predict(self, X):
                self.model.eval()
                Xs = self.scaler.transform(X)
                with torch.no_grad():
                    logits = self.model(torch.FloatTensor(Xs).unsqueeze(1))
                return (logits.argmax(1)).numpy()

            def predict_proba(self, X):
                self.model.eval()
                Xs = self.scaler.transform(X)
                with torch.no_grad():
                    logits = self.model(torch.FloatTensor(Xs).unsqueeze(1))
                return torch.softmax(logits, dim=1).numpy()

        return BiLSTMClassifier()
    except ImportError:
        return _get_dnn(n_features)


def train_baseline(name: str, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
    """
    Train a baseline model. Returns (model, y_pred_val, y_proba_val or None).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_val = np.asarray(X_val, dtype=np.float64)
    n_f = X_train.shape[1]
    if name == "SVM":
        m = _get_svm()
    elif name == "RandomForest":
        m = _get_rf()
    elif name == "XGBoost":
        n_pos = float(np.sum(y_train == 1))
        n_neg = float(len(y_train) - n_pos)
        spw = n_neg / max(1.0, n_pos)
        m = _get_xgb(scale_pos_weight=spw)
    elif name == "LightGBM":
        m = _get_lightgbm()
    elif name == "CatBoost":
        m = _get_catboost()
    elif name == "DNN":
        m = _get_dnn(n_f)
    elif name == "BiLSTM":
        m = _get_bilstm(n_f)
    else:
        raise ValueError(f"Unknown baseline: {name}")
    m.fit(X_train, y_train)
    y_pred = m.predict(X_val)
    try:
        y_proba = m.predict_proba(X_val)
    except Exception:
        y_proba = None
    return m, y_pred, y_proba


def train_lfgoa_abc_xgb(X_train, y_train, X_val, y_val, n_features: int, max_iter: int = 10):
    """HSoMLSDP LFGOA-ABC-XGB: XGBoost optimized with LFGOA_ABC. Returns (model, mask, y_pred_val, y_proba_val)."""
    from .egso_optimizer import LFGOA_ABC
    opt = LFGOA_ABC(n_particles=5, n_features=n_features, max_iter=max_iter)
    _, _, model, mask, _ = opt.optimize(X_train, y_train, X_val, y_val, xgb_only=True)
    if model is None:
        m = _get_xgb()
        m.fit(X_train, y_train)
        return m, None, m.predict(X_val), m.predict_proba(X_val) if hasattr(m, "predict_proba") else None
    idx = np.where(mask > 0)[0]
    X_va = X_val[:, idx]
    return model, mask, model.predict(X_va), model.predict_proba(X_va) if hasattr(model, "predict_proba") else None


def train_gfgoa_abc_xgb(X_train, y_train, X_val, y_val, n_features: int, max_iter: int = 10):
    """HSoMLSDP GFGOA-ABC-XGB: XGBoost optimized with GFGOA_ABC. Returns (model, mask, y_pred_val, y_proba_val)."""
    from .egso_optimizer import GFGOA_ABC
    opt = GFGOA_ABC(n_particles=5, n_features=n_features, max_iter=max_iter)
    _, _, model, mask, _ = opt.optimize(X_train, y_train, X_val, y_val, xgb_only=True)
    if model is None:
        m = _get_xgb()
        m.fit(X_train, y_train)
        return m, None, m.predict(X_val), m.predict_proba(X_val)
    idx = np.where(mask > 0)[0]
    X_va = X_val[:, idx]
    return model, mask, model.predict(X_va), model.predict_proba(X_va)


def train_standalone_abc(X_train, y_train, X_val, y_val, n_features: int, max_iter: int = 10):
    """Standalone ABC baseline."""
    from .egso_optimizer import StandaloneABC
    opt = StandaloneABC(n_particles=5, n_features=n_features, max_iter=max_iter)
    _, _, model, mask, _ = opt.optimize(X_train, y_train, X_val, y_val, xgb_only=True)
    if model is None:
        m = _get_xgb()
        m.fit(X_train, y_train)
        return m, None, m.predict(X_val), m.predict_proba(X_val) if hasattr(m, "predict_proba") else None
    idx = np.where(mask > 0)[0]
    X_va = X_val[:, idx]
    return model, mask, model.predict(X_va), model.predict_proba(X_va) if hasattr(model, "predict_proba") else None


def train_standalone_goa(X_train, y_train, X_val, y_val, n_features: int, max_iter: int = 10):
    """Standalone GOA baseline."""
    from .egso_optimizer import StandaloneGOA
    opt = StandaloneGOA(n_particles=5, n_features=n_features, max_iter=max_iter)
    _, _, model, mask, _ = opt.optimize(X_train, y_train, X_val, y_val, xgb_only=True)
    if model is None:
        m = _get_xgb()
        m.fit(X_train, y_train)
        return m, None, m.predict(X_val), m.predict_proba(X_val) if hasattr(m, "predict_proba") else None
    idx = np.where(mask > 0)[0]
    X_va = X_val[:, idx]
    return model, mask, model.predict(X_va), model.predict_proba(X_va) if hasattr(model, "predict_proba") else None