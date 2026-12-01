"""
Data loading, cleaning, scaling, and per-fold imbalance handling for the research pipeline.

Supports named datasets (NASA MDP, PROMISE, AEEEM) via dataset_config.json.

Leakage rule:
  - Any resampling (SMOTE/Tomek) is applied ONLY to the TRAIN partition within each fold.
  - Any scaler is fit ONLY on the TRAIN partition within each fold.

Dataset download (place files under paths referenced in ``dataset_config.json``):

- NASA MDP: https://github.com/klainfo/NASADefectDataset — expected e.g. CM1.csv, KC1.csv,
  KC4.csv, PC3.csv, PC5.csv, JM1.csv, MC1.csv, PC2.csv, PC4.csv under
  ``research_pipeline/datasets/nasa/`` (or the configured ``base_path``).
- PROMISE / SER: http://promise.site.uottawa.ca/SERepository/ — e.g. ant-1.7.csv, camel-1.6.csv
  under ``research_pipeline/datasets/promise/``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE

# Canonical 13-metric NASA/PROMISE schema (used when CSV matches this layout).
FEATURE_NAMES = [
    "loc", "v(g)", "ev(g)", "iv(g)", "lOCode", "lOComment", "lOBlank",
    "locCodeAndComment", "uniq_Op", "uniq_Opnd", "total_Op", "total_Opnd", "branchCount",
]
TARGET = "defects"

# Column name variants in CSVs -> canonical name (legacy loader only)
COLUMN_ALIASES = {
    "lOCode": "lOCode",
    "lOComment": "lOComment",
    "lOBlank": "lOBlank",
    "locCodeAndComment": "locCodeAndComment",
    "defect": "defects",
    "Defective": "defects",
}

# Last successfully loaded dataset feature order (updated by ``load_dataset``).
ACTIVE_FEATURE_NAMES: list[str] = list(FEATURE_NAMES)
ACTIVE_TARGET_COLUMN: str = TARGET

_TARGET_HINTS = (
    "label",
    "defective",
    "defects",
    "defect",
    "bugs",
    "class",
    "target",
    "is_bug",
    "is_defective",
)


def get_active_feature_names() -> list[str]:
    """Return feature column names for the last ``load_dataset`` call (or legacy default)."""
    return list(ACTIVE_FEATURE_NAMES)


def get_active_target_column() -> str:
    """Return logical target column name used in the last ``load_dataset`` call."""
    return str(ACTIVE_TARGET_COLUMN)


def suggest_imbalance_strategy(y: np.ndarray, dataset_key: str | None = None) -> str:
    """
    Map majority:minority ratio to a resampling strategy (train-only).

    Optional ``dataset_key`` (e.g. ``CM1``) applies curated NASA-MDP hints from
    the paper supplement; otherwise ratio bands are used.

    Args:
        y: Binary labels ``{0,1}``.
        dataset_key: Optional dataset name for dataset-specific defaults.

    Returns:
        One of ``none``, ``class_weight``, ``smote``, ``smotetomek``, ``adasyn``.
    """
    if dataset_key:
        hint = _IMBALANCE_STRATEGY_BY_DATASET.get(str(dataset_key).strip().upper())
        if hint is not None:
            return str(hint)
    y = np.asarray(y).astype(int).ravel()
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    if n0 == 0 or n1 == 0:
        return "none"
    maj, mi = max(n0, n1), min(n0, n1)
    r = float(maj) / float(max(mi, 1))
    if r <= 2.0:
        return "none"
    if r <= 6.0:
        return "class_weight"
    if r <= 15.0:
        return "smote"
    if r <= 60.0:
        return "smotetomek"
    return "adasyn"


# Per-dataset resampling policy, reached only via ``--imbalance-strategy auto``.
# The main results table uses a single uniform strategy; this dict is reported
# separately as an adaptive-policy ablation so tuning is never hidden in a headline number.
_IMBALANCE_STRATEGY_BY_DATASET: dict[str, str] = {
    "KC4": "none",
    "JM1": "class_weight",
    "KC1": "class_weight",
    "MC2": "class_weight",
    "CM1": "smote",
    "KC3": "smote",
    "PC3": "smote",
    "PC4": "smote",
    "MW1": "smotetomek",
    "PC1": "smotetomek",
    "PC5": "smotetomek",
    "MC1": "adasyn",
    "PC2": "adasyn",
}


def effective_cv_folds(y: np.ndarray, requested_folds: int) -> int:
    """
    Cap CV folds so stratified splits remain viable on small or imbalanced sets.

    Uses ``min(requested, minority_count, max(2, minority_count // 2))`` when
    the minority class has at least 4 samples (IEEE-style conservative cap);
    otherwise falls back to ``min(requested, minority_count)``.

    Args:
        y: Labels for the full dataset before splitting.
        requested_folds: User-requested fold count.

    Returns:
        Usable fold count for ``StratifiedKFold`` (at least 2).
    """
    y = np.asarray(y).astype(int).ravel()
    counts = np.bincount(y, minlength=2)
    minor = int(counts.min())
    req = max(2, int(requested_folds))
    if minor < 2:
        return max(2, min(req, max(2, len(y) // 2)))
    ratio_cap = max(2, minor // 2) if minor >= 4 else minor
    return max(2, min(req, minor, ratio_cap))


def _get_config() -> dict[str, Any]:
    """Load dataset config from research_pipeline/dataset_config.json."""
    config_path = Path(__file__).resolve().parent / "dataset_config.json"
    if not config_path.is_file():
        return {"base_path": "flask-backend/dataset", "datasets": {}}
    with config_path.open() as f:
        return json.load(f)


def get_paper_datasets() -> list[str]:
    """Return the exactly 12 NASA MDP datasets used in the paper."""
    cfg = _get_config()
    return cfg.get("paper_datasets", ["CM1", "JM1", "KC1", "KC3", "KC4", "MC1", "MC2", "MW1", "PC1", "PC2", "PC3", "PC4"])


def _dataset_entry_for_key(key_upper: str) -> tuple[str | None, str | None]:
    """
    Return ``(relative_csv_filename, target_column_hint)`` for a dataset key.

    ``target_column_hint`` may be ``None`` to trigger auto-detection.
    """
    cfg = _get_config()
    raw = (cfg.get("datasets") or {}).get(key_upper)
    if raw is None:
        return None, None
    if isinstance(raw, dict):
        return str(raw.get("file", "")).strip() or None, raw.get("target", None)
    return str(raw).strip(), None


def _find_csv_on_disk(base: Path, filename: str) -> Path:
    """Resolve ``filename`` under ``base`` with case-insensitive fallback."""
    fn = filename.strip()
    candidates = [base / fn, base / fn.lower(), base / fn.upper()]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    for p in base.glob("*.csv"):
        if p.name.lower() == fn.lower():
            return p.resolve()
    tried = ", ".join(str(c) for c in candidates[:3])
    raise FileNotFoundError(_dataset_help_message(filename, tried))


def _dataset_help_message(missing_name: str, attempted: str) -> str:
    """Human-readable hint when a CSV path is missing."""
    return (
        f"Dataset CSV not found for {missing_name!r} (tried path: {attempted}).\n"
        "NASA MDP (CM1, KC1, …): https://github.com/klainfo/NASADefectDataset\n"
        "PROMISE / SER (ant, camel, …): http://promise.site.uottawa.ca/SERepository/\n"
        "Set research_pipeline/dataset_config.json ``base_path`` to ``datasets/nasa`` "
        "and place CSVs under research_pipeline/datasets/nasa/, or use flask-backend/dataset/ "
        "as a fallback (repo searches both)."
    )


def _dataset_search_bases(config: dict[str, Any]) -> list[Path]:
    """Ordered list of directories to resolve dataset CSVs (primary config path first)."""
    rp = Path(__file__).resolve().parent
    roots: list[Path] = []
    primary = (rp / str(config.get("base_path", "."))).resolve()
    roots.append(primary)
    for extra in (
        rp / "datasets" / "nasa",
        # Repo-local NASA MDP CSVs (common in this workspace)
        rp.parent / "MDP",
        rp.parent / "flask-backend" / "dataset",
        rp / "datasets" / "promise",
    ):
        e = extra.resolve()
        if e not in roots and e.is_dir():
            roots.append(e)
    return roots


def _resolve_path(name_or_path: str) -> str:
    """
    Resolve dataset name or path to absolute CSV path.

    Args:
        name_or_path: Dataset key (e.g. ``CM1``) or filesystem path ending in ``.csv``.

    Returns:
        Absolute path string to an existing CSV file.

    Raises:
        FileNotFoundError: If the file does not exist (message includes download URLs).
    """
    raw = str(name_or_path).strip()
    if raw.lower().endswith(".csv"):
        p = Path(raw).expanduser().resolve()
        if p.is_file():
            return str(p)
        raise FileNotFoundError(_dataset_help_message(raw, str(p)))
    config = _get_config()
    name = raw.upper()
    fname, _ = _dataset_entry_for_key(name)
    file_key = fname if fname else (raw if raw.lower().endswith(".csv") else f"{raw}.csv")
    last_err: str | None = None
    for base in _dataset_search_bases(config):
        if not base.is_dir():
            continue
        try:
            return str(_find_csv_on_disk(base, file_key))
        except FileNotFoundError as ex:
            last_err = str(ex)
            continue
    tried = ", ".join(str(b) for b in _dataset_search_bases(config))
    raise FileNotFoundError(_dataset_help_message(file_key, tried if last_err is None else f"{tried}; {last_err}"))


def _legacy_layout_ok(df: pd.DataFrame) -> bool:
    """True if CSV matches the fixed 13-metric PROMISE-style layout."""
    cols = {str(c).strip().lower() for c in df.columns}
    return all(fn.lower() in cols for fn in FEATURE_NAMES) and (
        "defects" in cols or "defective" in cols or "label" in cols
    )


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to canonical FEATURE_NAMES + TARGET (legacy CSVs)."""
    out = pd.DataFrame()
    for col in df.columns:
        c = col.strip()
        key = None
        if c in FEATURE_NAMES + [TARGET]:
            key = c
        elif c in COLUMN_ALIASES:
            key = COLUMN_ALIASES[c]
        else:
            for can in FEATURE_NAMES + [TARGET]:
                if c.lower() == can.lower():
                    key = can
                    break
        if key is not None:
            out[key] = df[col]
    return out


def _detect_target_column(df: pd.DataFrame, hint: str | None) -> str:
    """Pick the label column using config hint or common NASA/PROMISE names."""
    if hint and str(hint).strip() == "":
        hint = None
    if hint is not None and hint in df.columns:
        return str(hint)
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for key in _TARGET_HINTS:
        if key in lower_map:
            return str(lower_map[key])
    return str(df.columns[-1])


def _encode_target_series(s: pd.Series) -> np.ndarray:
    """Encode binary defect labels from strings (Y/N) or numeric columns."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(np.int64).values
    if pd.api.types.is_numeric_dtype(s):
        return (s.astype(float).values > 0.5).astype(np.int64)
    up = s.astype(str).str.strip().str.upper()
    return up.isin(("Y", "YES", "TRUE", "1", "T", "DEFECT", "DEFECTIVE", "BUG")).astype(np.int64).values


def load_dataset(name_or_path: str):
    """
    Load a dataset by name (e.g. CM1) or absolute/relative ``.csv`` path.

    If the CSV matches the legacy 13-metric layout, features are aligned to
    ``FEATURE_NAMES`` + ``defects``. Otherwise all numeric columns except the
    detected target are used (NASA MDP wide tables with different column counts).

    Returns:
        ``(X, y)`` where ``X`` is a ``DataFrame`` of numeric features and ``y`` a
        binary ``Series``/array-compatible vector. Updates module-level
        ``ACTIVE_FEATURE_NAMES`` / ``ACTIVE_TARGET_COLUMN`` for downstream code.
    """
    global ACTIVE_FEATURE_NAMES, ACTIVE_TARGET_COLUMN

    raw_key = str(name_or_path).strip()
    path = _resolve_path(name_or_path)
    df0 = pd.read_csv(path)
    hint: str | None = None
    if not raw_key.lower().endswith(".csv"):
        _, hint = _dataset_entry_for_key(raw_key.upper())

    if _legacy_layout_ok(df0):
        df = _normalize_columns(df0)
        if TARGET not in df.columns:
            raise ValueError(f"Missing target column after normalize: expected near {TARGET!r}")
        for c in FEATURE_NAMES:
            if c not in df.columns:
                df[c] = 0.0
        df = df.reindex(columns=FEATURE_NAMES + [TARGET], fill_value=0.0)
        X = df[FEATURE_NAMES].copy()
        y_raw = df[TARGET]
        if y_raw.dtype == object or y_raw.dtype == bool or pd.api.types.is_string_dtype(y_raw):
            y = (y_raw.astype(str).str.lower().isin(("true", "yes", "1", "1.0", "y"))).astype(np.int64)
        else:
            y = (y_raw.astype(float) > 0.5).astype(np.int64)
        ACTIVE_FEATURE_NAMES = list(FEATURE_NAMES)
        ACTIVE_TARGET_COLUMN = TARGET
        return X, y

    tgt = _detect_target_column(df0, hint)
    ACTIVE_TARGET_COLUMN = tgt
    y = pd.Series(_encode_target_series(df0[tgt]), name="defect")

    feat_df = df0.drop(columns=[tgt], errors="ignore").copy()
    num_cols: list[str] = []
    for c in feat_df.columns:
        if pd.api.types.is_numeric_dtype(feat_df[c]):
            num_cols.append(str(c))
        else:
            conv = pd.to_numeric(feat_df[c], errors="coerce")
            if conv.notna().sum() > max(5, len(feat_df) // 10):
                feat_df[c] = conv
                num_cols.append(str(c))
    if not num_cols:
        raise ValueError(f"No numeric feature columns found after excluding target {tgt!r}")
    X = feat_df[num_cols].copy().astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ACTIVE_FEATURE_NAMES = list(X.columns)
    return X, y


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicates and impute missing values with median.
    """
    df = df.drop_duplicates()
    imp = SimpleImputer(strategy="median")
    cols = [c for c in df.columns if df[c].dtype in (np.float64, np.int64, "float64", "int64")]
    if cols:
        df = df.copy()
        df[cols] = imp.fit_transform(df[cols])
    return df


def feature_filter_mask(
    X: np.ndarray,
    y: np.ndarray,
    *,
    relevance_threshold: float | None = None,
    collinearity_threshold: float | None = None,
) -> np.ndarray:
    """
    Boolean keep-mask combining a label-relevance filter and a pairwise redundancy filter.

    Both are computed on the training partition only. Constant columns are always
    dropped. If every column would be removed the mask falls back to keeping all
    columns so downstream training never sees an empty matrix.

    Args:
        X: Training features, shape ``(n_samples, n_features)``.
        y: Binary training labels.
        relevance_threshold: Drop columns with ``|corr(x_i, y)| <= threshold``.
        collinearity_threshold: For pairs with ``|corr(x_i, x_j)| > threshold``,
            drop whichever of the two is less correlated with the label.

    Returns:
        Boolean array of length ``n_features``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).ravel()
    n_cols = int(X.shape[1])
    mask = np.ones(n_cols, dtype=bool)

    variances = X.var(axis=0)
    mask &= variances >= 1e-12

    with np.errstate(invalid="ignore", divide="ignore"):
        label_corr = np.zeros(n_cols, dtype=float)
        if len(np.unique(y)) >= 2:
            y_c = y - y.mean()
            y_norm = float(np.sqrt(np.sum(y_c**2)))
            X_c = X - X.mean(axis=0)
            x_norm = np.sqrt(np.sum(X_c**2, axis=0))
            denom = x_norm * y_norm
            label_corr = np.where(denom > 0, (X_c.T @ y_c) / np.where(denom > 0, denom, 1.0), 0.0)
    label_corr = np.nan_to_num(label_corr, nan=0.0)

    if relevance_threshold is not None and len(np.unique(y)) >= 2:
        mask &= np.abs(label_corr) > float(relevance_threshold)

    if collinearity_threshold is not None and mask.sum() > 1:
        keep_idx = np.where(mask)[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.corrcoef(X[:, keep_idx], rowvar=False)
        corr = np.nan_to_num(np.atleast_2d(corr), nan=0.0)
        thr = float(collinearity_threshold)
        # Walk pairs in a fixed order so the result is deterministic.
        for a in range(len(keep_idx)):
            if not mask[keep_idx[a]]:
                continue
            for b in range(a + 1, len(keep_idx)):
                if not mask[keep_idx[b]]:
                    continue
                if abs(corr[a, b]) > thr:
                    weaker = keep_idx[b] if abs(label_corr[keep_idx[a]]) >= abs(label_corr[keep_idx[b]]) else keep_idx[a]
                    mask[weaker] = False
                    if weaker == keep_idx[a]:
                        break

    if not np.any(mask):
        mask = np.ones(n_cols, dtype=bool)
    return mask


def get_fold_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    scale_fit_on_train: bool = True,
    random_state: int = 42,
    scaler_kind: str = "minmax",
    apply_iqr_outlier_removal: bool = False,
    imbalance_strategy: str = "smotetomek",
    dataset_key: str | None = None,
    pearson_threshold: float | None = None,
    collinearity_threshold: float | None = None,
):
    """
    Apply scaler (fit on train if scale_fit_on_train) and optional imbalance handling on train only.

    Two independent Pearson-based filters run on the *training* partition only:

    * ``pearson_threshold`` is a **relevance** filter: drop metrics whose absolute
      correlation with the label is at or below the threshold.
    * ``collinearity_threshold`` is a **redundancy** filter: for any pair of
      metrics with ``|r| >`` the threshold, drop the one that correlates less with
      the label. The 40-metric Shepperd schema contains many near-duplicate size
      and Halstead measures, so this materially shrinks the search space.

    imbalance_strategy: ``smotetomek`` | ``smote`` | ``adasyn`` | ``borderline`` | ``none`` |
    ``class_weight`` | ``auto`` (``auto`` uses ``suggest_imbalance_strategy`` on ``y_train``;
    pass ``dataset_key`` for curated NASA-MDP defaults).

    Returns:
        Tuple ``(X_train_bal, y_train_bal, X_val_s, y_val, scaler, feature_mask)`` where
        ``feature_mask`` is the combined boolean keep-mask over the original columns.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).astype(int)
    X_val = np.asarray(X_val, dtype=float)
    y_val = np.asarray(y_val).astype(int)

    if apply_iqr_outlier_removal:
        X_train, y_train = remove_outliers_iqr_preserving_minority(
            X_train, y_train, minority_label=1, multiplier=3.0
        )

    if str(scaler_kind).lower() == "standard":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler(feature_range=(0, 1))

    X_train_s = scaler.fit_transform(X_train) if scale_fit_on_train else X_train
    X_val_s = scaler.transform(X_val) if scale_fit_on_train else X_val

    pearson_mask = None
    if pearson_threshold is not None or collinearity_threshold is not None:
        mask = feature_filter_mask(
            X_train_s,
            y_train,
            relevance_threshold=pearson_threshold,
            collinearity_threshold=collinearity_threshold,
        )
        X_train_s = X_train_s[:, mask]
        X_val_s = X_val_s[:, mask]
        pearson_mask = mask

    strat = str(imbalance_strategy or "smotetomek").lower()
    if strat == "auto":
        strat = suggest_imbalance_strategy(y_train, dataset_key=dataset_key)

    if strat in ("none", "class_weight"):
        return X_train_s, y_train, X_val_s, y_val, scaler, pearson_mask

    kn = _safe_smote_k_neighbors(y_train)
    if strat == "smotetomek":
        sampler = SMOTETomek(
            random_state=random_state,
            smote=SMOTE(random_state=random_state, k_neighbors=kn),
        )
    elif strat == "smote":
        sampler = SMOTE(random_state=random_state, k_neighbors=kn)
    elif strat == "adasyn":
        n_min = int(np.sum(y_train == 1))
        nn = max(1, min(kn, n_min - 1)) if n_min > 1 else 1
        sampler = ADASYN(random_state=random_state, n_neighbors=nn)
    elif strat == "borderline":
        sampler = BorderlineSMOTE(random_state=random_state, k_neighbors=kn)
    else:
        sampler = SMOTETomek(
            random_state=random_state,
            smote=SMOTE(random_state=random_state, k_neighbors=kn),
        )

    X_train_bal, y_train_bal = sampler.fit_resample(X_train_s, y_train)
    return X_train_bal, y_train_bal, X_val_s, y_val, scaler, pearson_mask


def compare_imbalance_strategies(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Train a fixed RandomForest on the same features under several imbalance strategies.

    Args:
        X_train: Training features (numeric).
        y_train: Training labels (binary).
        X_val: Validation features.
        y_val: Validation labels.
        random_state: RNG seed for resamplers and the forest.

    Returns:
        DataFrame with columns ``strategy``, ``f1``, ``g_mean`` (validation).
    """
    from sklearn.ensemble import RandomForestClassifier
    from research_pipeline.evaluation import compute_all_metrics

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).astype(int)
    X_val = np.asarray(X_val, dtype=float)
    y_val = np.asarray(y_val).astype(int)

    strategies = ("smotetomek", "smote", "adasyn", "borderline", "none", "class_weight")
    rows: List[Dict[str, Any]] = []
    for strat in strategies:
        Xb, yb, Xvs, yvs, _, _ = get_fold_data(
            X_train,
            y_train,
            X_val,
            y_val,
            scale_fit_on_train=True,
            random_state=random_state,
            scaler_kind="standard",
            apply_iqr_outlier_removal=False,
            imbalance_strategy=strat,
        )
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=random_state,
            class_weight="balanced" if strat == "class_weight" else None,
        )
        clf.fit(Xb, yb)
        y_pred = clf.predict(Xvs)
        y_proba = clf.predict_proba(Xvs)
        m = compute_all_metrics(y_val, y_pred, y_proba)
        rows.append(
            {
                "strategy": strat,
                "f1": float(m["f1_weighted"]),
                "g_mean": float(m.get("g_mean", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def remove_outliers_iqr(X: np.ndarray, y: np.ndarray, multiplier: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Legacy global IQR on all rows (can remove rare defective points). Prefer
    :func:`remove_outliers_iqr_preserving_minority` for defect prediction.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    if len(X) == 0:
        return X, y
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)
    iqr = q3 - q1
    lo = q1 - float(multiplier) * iqr
    hi = q3 + float(multiplier) * iqr
    mask = np.all((X >= lo) & (X <= hi), axis=1)
    return X[mask], y[mask]


def remove_outliers_iqr_preserving_minority(
    X: np.ndarray,
    y: np.ndarray,
    *,
    minority_label: int = 1,
    multiplier: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    IQR bounds from **majority (non-defective) rows only**; keep all minority samples.

    Defective modules often lie in the tails of metric distributions; global IQR
    cleaning can delete most positives. This variant only drops majority rows that
    violate bounds learned from the majority class.

    Args:
        X: Feature matrix ``(n, d)``.
        y: Binary labels.
        minority_label: Positive class label (default ``1`` = defective).
        multiplier: IQR multiplier (default ``3.0``, less aggressive than ``1.5``).

    Returns:
        Filtered ``(X, y)``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).ravel()
    if len(X) == 0:
        return X, y
    maj_mask = y != int(minority_label)
    if int(np.sum(maj_mask)) < 5:
        return X, y
    X0 = X[maj_mask]
    q1 = np.percentile(X0, 25, axis=0)
    q3 = np.percentile(X0, 75, axis=0)
    iqr = q3 - q1 + 1e-12
    lo = q1 - float(multiplier) * iqr
    hi = q3 + float(multiplier) * iqr
    in_box = np.all((X >= lo) & (X <= hi), axis=1)
    keep = (y == int(minority_label)) | in_box
    return X[keep], y[keep]


def _safe_smote_k_neighbors(y: np.ndarray) -> int:
    """``k_neighbors`` for SMOTE variants: never exceeds minority count - 1."""
    y = np.asarray(y).astype(int).ravel()
    k = int(np.sum(y == 1))
    if k < 2:
        return 1
    return max(1, min(5, k - 1))
