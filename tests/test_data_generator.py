import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.data_generator import generate_transactions


def test_generate_returns_dataframe():
    df = generate_transactions(n_total=1000, seed=42)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 900


def test_required_columns():
    df = generate_transactions(n_total=500, seed=1)
    required = [
        "transaction_id", "timestamp", "account_id", "merchant_category",
        "amount", "merchant_country", "card_present", "device_type",
        "ip_address", "is_fraud", "fraud_type",
    ]
    for col in required:
        assert col in df.columns, f"Missing column: {col}"


def test_fraud_injected():
    df = generate_transactions(n_total=5000, seed=42)
    fraud = df[df["is_fraud"] == True]
    assert len(fraud) > 0, "No fraud transactions found"
    assert len(fraud) < len(df) * 0.2, "Too many fraud transactions"


def test_fraud_types_present():
    df = generate_transactions(n_total=5000, seed=42)
    fraud = df[df["is_fraud"] == True]
    types = fraud["fraud_type"].unique()
    expected = {"velocity_attack", "location_anomaly", "cnp_cluster", "unusual_amount", "new_device"}
    for t in expected:
        assert t in types, f"Missing fraud type: {t}"


def test_sorted_by_timestamp():
    df = generate_transactions(n_total=1000, seed=7)
    timestamps = pd.to_datetime(df["timestamp"])
    assert timestamps.is_monotonic_increasing, "Transactions not sorted by time"


def test_velocity_attack_pattern():
    df = generate_transactions(n_total=10000, seed=42)
    velocity = df[df["fraud_type"] == "velocity_attack"]
    assert len(velocity) > 0
    # Check at least one account has multiple rapid transactions
    acct_counts = velocity.groupby("account_id").size()
    assert acct_counts.max() >= 5, "Velocity attack should have multiple txns per account"


def test_no_nulls():
    df = generate_transactions(n_total=2000, seed=42)
    assert df.notnull().all().all(), "Null values found in generated data"
