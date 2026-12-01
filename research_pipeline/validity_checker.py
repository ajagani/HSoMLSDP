"""
Threats-to-validity checks for the SDP pipeline.

Writes ``validity_report.txt`` (and JSON) under ``outputs/validity/`` with:
- Scaler/resampling leakage sanity (fit on train only vs accidental test fit)
- Class imbalance ratio per configured dataset (flag if > 10:1)
- Duplicate-row overlap between train and test in a stratified fold
- Lightweight reproducibility (numpy RNG + deterministic fold indices)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research_pipeline.data_loader import (
    TARGET,
    _get_config,
    clean_dataset,
    effective_cv_folds,
    get_active_feature_names,
    load_dataset,
)


def _lines(*parts: str) -> str:
    return "\n".join(parts) + "\n"


def _imbalance_ratio(y: np.ndarray) -> float:
    y = np.asarray(y).astype(int).ravel()
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    if n0 == 0 or n1 == 0:
        return float("inf")
    maj, mi = max(n0, n1), min(n0, n1)
    return float(maj) / float(mi)


def _prepare_df(name: str):
    X, y = load_dataset(name)
    feat_cols = get_active_feature_names()
    if isinstance(X, pd.DataFrame):
        df = X.copy()
    else:
        df = pd.DataFrame(np.asarray(X), columns=feat_cols)
    df[TARGET] = np.asarray(y).ravel()
    df = clean_dataset(df)
    return df, list(feat_cols)


def _scaler_leakage_demo(X_train: np.ndarray, X_test: np.ndarray) -> str:
    s_ok = StandardScaler()
    tr_ok = s_ok.fit_transform(X_train)
    te_ok = s_ok.transform(X_test)
    s_bad = StandardScaler()
    s_bad.fit(np.vstack([X_train, X_test]))
    te_bad = s_bad.transform(X_test)
    delta = float(np.linalg.norm(te_ok - te_bad))
    return _lines(
        "=== Data leakage (scaling) ===",
        "Correct: scaler.fit(train).transform(test).",
        f"Demonstration: || transform_test_correct - transform_test_if_fitted_on_train_plus_test ||_2 = {delta:.6f}",
        "(Non-zero indicates test statistics influenced the scaling when fit incorrectly on train+test.)",
    )


def _duplicate_overlap_report(X: np.ndarray, y: np.ndarray, n_folds: int = 5) -> str:
    n_splits = effective_cv_folds(y, n_folds)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    tr, te = next(skf.split(X, y))
    df = pd.DataFrame(np.hstack([X, y.reshape(-1, 1)]))
    tr_df, te_df = df.iloc[tr], df.iloc[te]
    tr_set = {hashlib.md5(row.values.tobytes()).hexdigest() for _, row in tr_df.iterrows()}
    te_set = {hashlib.md5(row.values.tobytes()).hexdigest() for _, row in te_df.iterrows()}
    inter = len(tr_set & te_set)
    return _lines(
        "=== Train/test duplicate rows (fold 0, hashed rows incl. label) ===",
        f"Fold splits: {n_splits}",
        f"Identical hashed rows in both train and test: {inter}",
        "(Ideal: 0 unless dataset contains exact duplicate records.)",
    )


def _rng_repro() -> str:
    np.random.seed(0)
    a = np.random.randn(5)
    np.random.seed(0)
    b = np.random.randn(5)
    ok = bool(np.allclose(a, b))
    return _lines(
        "=== Runtime reproducibility (NumPy) ===",
        f"Identical draws after re-seeding: {ok}",
        "Note: full EGSO runs may still vary with BLAS threads / GPU; use OMP_NUM_THREADS=1 for stricter repeats.",
    )


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "outputs" / "validity"
    out.mkdir(parents=True, exist_ok=True)
    cfg = _get_config()
    ds_map = cfg.get("datasets") or {}

    chunks: list[str] = []
    chunks.append("HSoMLSDP / EHSO — automated validity notes\n")

    # Per-dataset imbalance
    rows = []
    for name in sorted(ds_map.keys()):
        try:
            df, _ = _prepare_df(name)
            y = df[TARGET].values.astype(int)
            r = _imbalance_ratio(y)
            flag = "FLAG" if r > 10 else "ok"
            rows.append({"dataset": name, "imbalance_ratio_maj_min": r, "note": flag})
        except Exception as e:
            rows.append({"dataset": name, "imbalance_ratio_maj_min": None, "note": f"skip: {e}"})
    chunks.append("=== Class imbalance (cleaned dataframe) ===\n")
    chunks.append(pd.DataFrame(rows).to_string(index=False))
    chunks.append("")

    # Demo datasets that load
    demo_name = "CM1" if "CM1" in ds_map else next(iter(ds_map.keys()))
    try:
        df, feats = _prepare_df(demo_name)
        X = df[feats].values.astype(float)
        y = df[TARGET].values.astype(int)
        skf = StratifiedKFold(
            n_splits=effective_cv_folds(y, 5), shuffle=True, random_state=42
        )
        tr, te = next(skf.split(X, y))
        chunks.append(_scaler_leakage_demo(X[tr], X[te]))
        chunks.append(_duplicate_overlap_report(X, y, 5))
    except Exception as e:
        chunks.append(_lines("=== Skipped numeric demos ===", str(e)))

    chunks.append(_rng_repro())
    chunks.append(
        _lines(
            "=== Preprocessing / resampling (design) ===",
            "SMOTE / ADASYN / SMOTETomek are applied only to the training partition inside each fold.",
            "Validation and test sets are scaled with the scaler fit on training data only.",
            "See research_pipeline/main_pipeline.py::run_one_fold and data_loader.get_fold_data.",
        )
    )

    text = "\n".join(chunks)
    (out / "validity_report.txt").write_text(text, encoding="utf-8")
    (out / "validity_imbalance.json").write_text(
        json.dumps(rows, indent=2, default=str), encoding="utf-8"
    )
    print(f"Wrote {out / 'validity_report.txt'}", flush=True)


if __name__ == "__main__":
    main()
