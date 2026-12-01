"""
Dataset characteristics table for the paper.

Reports raw and post-cleaning row counts, feature counts, and defect rates so
Table I in the manuscript describes the data the models actually see rather than
the numbers printed on the dataset's landing page.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from research_pipeline.data_loader import (  # noqa: E402
    TARGET,
    clean_dataset,
    get_active_feature_names,
    load_dataset,
)

DEFAULT_DATASETS = ["CM1", "JM1", "KC1", "KC3", "KC4", "MC1", "MC2", "MW1", "PC1", "PC2", "PC3", "PC4"]


def profile_datasets(names: list[str]) -> pd.DataFrame:
    """
    Build one row per dataset with raw/clean sizes, feature count and imbalance ratio.

    Args:
        names: Dataset keys resolvable by ``load_dataset``.

    Returns:
        DataFrame with columns ``dataset``, ``raw_instances``, ``instances``,
        ``features``, ``defective``, ``defect_rate``, ``imbalance_ratio``.
    """
    rows = []
    for name in names:
        try:
            X, y = load_dataset(name)
        except FileNotFoundError as exc:
            print(f"Skip {name}: {exc}", flush=True)
            continue
        feat_cols = get_active_feature_names()
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=feat_cols)
        raw_n = int(len(df))
        df[TARGET] = np.asarray(y).ravel()
        df = clean_dataset(df)
        y_clean = df[TARGET].values.astype(int)
        n = int(len(df))
        pos = int((y_clean == 1).sum())
        neg = n - pos
        rows.append(
            {
                "dataset": name,
                "raw_instances": raw_n,
                "instances": n,
                "features": int(len(feat_cols)),
                "defective": pos,
                "non_defective": neg,
                "defect_rate": round(100.0 * pos / max(n, 1), 2),
                "imbalance_ratio": round(neg / max(pos, 1), 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset characteristics for the paper")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(__file__), "..", "outputs", "metrics", "dataset_characteristics.csv"),
    )
    args = parser.parse_args()

    df = profile_datasets(args.datasets)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))
    print(f"\nWrote {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
