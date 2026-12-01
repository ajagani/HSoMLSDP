"""
Stacking ensemble (SOASE-style): multiple base learners + logistic meta-learner.

Meta-learner is trained on **out-of-fold** base-model probability predictions
(StratifiedKFold on the training set), then base models are refit on the full
training set for deployment inference.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def _positive_class_column(proba: np.ndarray) -> np.ndarray:
    """
    Extract a 1D positive-class score from ``predict_proba`` output.

    Args:
        proba: Shape ``(n,)``, ``(n, 1)``, or ``(n, 2+)``.

    Returns:
        1D array of length ``n``.
    """
    p = np.asarray(proba, dtype=float)
    if p.ndim == 1:
        return p.ravel()
    if p.shape[1] == 1:
        return p[:, 0].ravel()
    return p[:, 1].ravel()


class OOFStackingClassifier(BaseEstimator, ClassifierMixin):
    """
    Stacking classifier with explicit OOF meta-training.

    Args:
        base_builders: Callable ``(random_state) -> (name, estimator)`` for each base.
        meta_estimator: Fitted on shape ``(n_samples, n_bases)`` of OOF positive-class
            probabilities (binary classification).
        cv: Number of folds for OOF predictions.
        random_state: Seed for CV splits and estimators.
    """

    def __init__(
        self,
        base_builders: Sequence[Callable[[int], Tuple[str, Any]]],
        meta_estimator: Optional[LogisticRegression] = None,
        *,
        cv: int = 5,
        random_state: int = 42,
    ) -> None:
        self.base_builders = list(base_builders)
        self.meta_estimator = meta_estimator or LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        )
        self.cv = int(cv)
        self.random_state = int(random_state)
        self.fitted_bases_: List[Tuple[str, Any]] = []
        self.meta_: Optional[LogisticRegression] = None
        self.classes_: np.ndarray | None = None

    @property
    def named_estimators_(self) -> dict[str, Any]:
        """Sklearn-compatible map for SHAP / inspection (fitted bases only)."""
        return {name: est for name, est in self.fitted_bases_}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OOFStackingClassifier":
        """
        Fit base models with OOF predictions, train meta-learner, refit bases on full data.

        Args:
            X: Training features, shape ``(n_samples, n_features)``.
            y: Binary labels ``{0,1}``.

        Returns:
            ``self`` (fitted).
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int).ravel()
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("OOFStackingClassifier currently supports binary classification only.")
        n_samples = X.shape[0]
        n_bases = len(self.base_builders)
        oof = np.zeros((n_samples, n_bases), dtype=float)
        pos = int(np.sum(y == 1))
        neg = int(n_samples - pos)
        max_splits = max(2, min(pos, neg)) if min(pos, neg) >= 1 else 2
        n_splits = int(max(2, min(self.cv, max_splits, n_samples // 2)))
        n_splits = min(n_splits, n_samples - 1) if n_samples > 2 else 2
        skf = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_va = X[va_idx]
            for b, builder in enumerate(self.base_builders):
                _, est = builder(self.random_state + 11 * b + fold_idx)
                est = clone(est)
                est.fit(X_tr, y_tr)
                proba = est.predict_proba(X_va)
                oof[va_idx, b] = _positive_class_column(proba).astype(float)
        self.meta_ = clone(self.meta_estimator)
        self.meta_.fit(oof, y)
        self.fitted_bases_ = []
        for b, builder in enumerate(self.base_builders):
            name, est = builder(self.random_state + 101 * b)
            est = clone(est)
            est.fit(X, y)
            self.fitted_bases_.append((name, est))
        return self

    def __getstate__(self):
        """
        Make the estimator joblib/pickle-safe.

        `base_builders` contains local callables (closures) which are not picklable.
        After fitting, we only need the fitted base estimators (`fitted_bases_`) and
        meta model (`meta_`) for inference.
        """
        d = dict(self.__dict__)
        # Drop unpicklable callables (keep as empty list so repr is stable).
        d["base_builders"] = []
        return d

    def __setstate__(self, state):
        self.__dict__.update(state)
        if getattr(self, "base_builders", None) is None:
            self.base_builders = []

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Args:
            X: Features, shape ``(n_samples, n_features)``.

        Returns:
            Class probabilities, shape ``(n_samples, 2)``.
        """
        if self.meta_ is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.asarray(X, dtype=float)
        cols = []
        for _, est in self.fitted_bases_:
            cols.append(_positive_class_column(est.predict_proba(X)).astype(float))
        meta_x = np.column_stack(cols)
        return self.meta_.predict_proba(meta_x)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Args:
            X: Features.

        Returns:
            Predicted class labels.
        """
        p = self.predict_proba(X)
        return (p[:, 1] >= 0.5).astype(int)


def _extended_base_builders(
    base_params: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    random_state: int = 42,
) -> List[Any]:
    """
    Build factory callables for RF, XGBoost, DT, MLP, SVM (Extended configuration).

    Args:
        base_params: Optional per-model kwargs under keys ``rf``, ``xgb``, ``dt``, ``mlp``, ``svc``.
        random_state: Default seed passed into estimators.

    Returns:
        List of ``lambda rs: (name, unfitted_estimator)`` callables.
    """
    bp = base_params or {}
    rf_p = dict(bp.get("rf", {}))
    xgb_p = dict(bp.get("xgb", {}))
    dt_p = dict(bp.get("dt", {}))
    mlp_p = dict(bp.get("mlp", {}))
    svc_p = dict(bp.get("svc", {}))

    rf_jobs = int(rf_p.pop("n_jobs", -1))
    xgb_jobs = xgb_p.pop("n_jobs", None)

    def rf_builder(rs: int) -> Tuple[str, RandomForestClassifier]:
        return (
            "rf",
            RandomForestClassifier(random_state=rs, n_jobs=rf_jobs, **rf_p),
        )

    def xgb_builder(rs: int) -> Tuple[str, XGBClassifier]:
        return (
            "xgb",
            XGBClassifier(
                random_state=rs,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
                n_jobs=xgb_jobs,
                **xgb_p,
            ),
        )

    def dt_builder(rs: int) -> Tuple[str, DecisionTreeClassifier]:
        return ("dt", DecisionTreeClassifier(random_state=rs, **dt_p))

    def svc_builder(rs: int) -> Tuple[str, SVC]:
        return (
            "svc",
            SVC(
                probability=True,
                random_state=rs,
                class_weight="balanced",
                **({"kernel": "rbf"} | svc_p),
            ),
        )

    def mlp_builder(rs: int) -> Tuple[str, MLPClassifier]:
        return (
            "mlp",
            MLPClassifier(
                max_iter=int(mlp_p.pop("max_iter", 200)),
                random_state=rs,
                early_stopping=False,
                **mlp_p,
            ),
        )

    return [rf_builder, xgb_builder, dt_builder, mlp_builder, svc_builder]


def _paper_base_builders(
    base_params: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    random_state: int = 42,
) -> List[Any]:
    """
    Build factory callables for DT, RF, XGBoost (Paper configuration).
    """
    bp = base_params or {}
    rf_p = dict(bp.get("rf", {}))
    xgb_p = dict(bp.get("xgb", {}))
    dt_p = dict(bp.get("dt", {}))
    rf_jobs = int(rf_p.pop("n_jobs", -1))
    xgb_jobs = xgb_p.pop("n_jobs", None)

    def rf_builder(rs: int) -> Tuple[str, RandomForestClassifier]:
        return (
            "rf",
            RandomForestClassifier(random_state=rs, n_jobs=rf_jobs, **rf_p),
        )

    def xgb_builder(rs: int) -> Tuple[str, XGBClassifier]:
        return (
            "xgb",
            XGBClassifier(
                random_state=rs,
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
                n_jobs=xgb_jobs,
                **xgb_p,
            ),
        )

    def dt_builder(rs: int) -> Tuple[str, DecisionTreeClassifier]:
        return ("dt", DecisionTreeClassifier(random_state=rs, **dt_p))

    return [dt_builder, rf_builder, xgb_builder]


def _default_base_builders(
    base_params: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    random_state: int = 42,
) -> List[Any]:
    """
    Default base builders. Returns the 3 base learners from the paper (DT, RF, XGB).
    """
    return _paper_base_builders(base_params, random_state=random_state)


def train_stacking_ensemble(
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    random_state: int = 42,
    base_params: Optional[Dict[str, Dict[str, Any]]] = None,
    n_base_learners: int = 3,
) -> Tuple[OOFStackingClassifier, None]:
    """
    Train OOF stacking with base learners (default 3: DT, RF, XGB) and LR meta.

    Args:
        X: Training matrix.
        y: Labels.
        cv: Folds for OOF meta-features.
        random_state: Global seed.
        base_params: Per-model kwargs for RF, XGB, DT only (from swarm decode).
        n_base_learners: Number of base learners to use (3 for paper, 5 for extended).

    Returns:
        Tuple of ``(fitted OOFStackingClassifier, None)`` (second value reserved).
    """
    if n_base_learners == 5:
        builders = _extended_base_builders(base_params, random_state=random_state)
    else:
        builders = _default_base_builders(base_params, random_state=random_state)
    meta = LogisticRegression(max_iter=2000, random_state=random_state)
    model = OOFStackingClassifier(
        base_builders=builders,
        meta_estimator=meta,
        cv=cv,
        random_state=random_state,
    )
    model.fit(np.asarray(X, dtype=float), np.asarray(y).astype(int))
    return model, None


def predict_ensemble(model: OOFStackingClassifier, X: np.ndarray) -> np.ndarray:
    """
    Args:
        model: Fitted ``OOFStackingClassifier``.
        X: Features.

    Returns:
        Class predictions.
    """
    return model.predict(np.asarray(X, dtype=float))


def predict_proba_ensemble(model: OOFStackingClassifier, X: np.ndarray) -> np.ndarray:
    """
    Args:
        model: Fitted ``OOFStackingClassifier``.
        X: Features.

    Returns:
        Class probabilities.
    """
    return model.predict_proba(np.asarray(X, dtype=float))
