import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.data_generator import generate_transactions
from src.features import FeatureEngineer


def test_transform_batch():
    df = generate_transactions(n_total=2000, seed=42)
    fe = FeatureEngineer()
    X = fe.fit(df).transform_batch(df)
    assert X.shape[0] == len(df)
    assert X.shape[1] == 16  # 16 features


def test_transform_single():
    df = generate_transactions(n_total=1000, seed=42)
    fe = FeatureEngineer().fit(df)
    txn = df.iloc[0].to_dict()
    result = fe.transform_single(txn, [], 50.0)
    assert result.shape == (1, 16)


def test_no_nans_in_features():
    df = generate_transactions(n_total=1000, seed=42)
    fe = FeatureEngineer()
    X = fe.fit(df).transform_batch(df)
    assert not X.isnull().any().any(), "NaN values in features"


def test_rolling_features_nonnegative():
    df = generate_transactions(n_total=2000, seed=42)
    fe = FeatureEngineer()
    X = fe.fit(df).transform_batch(df)
    rolling_cols = ["txn_count_1min", "txn_count_5min", "txn_count_1hr", "amount_sum_5min", "amount_sum_1hr"]
    for col in rolling_cols:
        assert (X[col] >= 0).all(), f"Negative values in {col}"
