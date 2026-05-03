"""Synthetic financial transaction generator with injected fraud patterns."""

import csv
import hashlib
import os
import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

COUNTRIES = ["US", "CA", "GB", "DE", "FR", "JP", "AU", "IN", "BR", "MX", "SG", "AE", "KR", "IT", "ES"]
COUNTRY_WEIGHTS = [0.40, 0.12, 0.10, 0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01]

MERCHANT_CATEGORIES = [
    "grocery", "gas_station", "restaurant", "online_retail", "electronics",
    "travel", "entertainment", "healthcare", "utilities", "subscription",
    "pharmacy", "department_store", "online_marketplace", "food_delivery",
    "ride_share",
]

DEVICE_TYPES = ["mobile", "desktop", "pos_terminal", "atm", "tablet"]


def _country():
    return random.choices(COUNTRIES, weights=COUNTRY_WEIGHTS, k=1)[0]


def _ip():
    return f"{random.randint(1,255)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(0,255)}"


def _device(account_devices: set[str]):
    if random.random() < 0.7:
        return random.choice(list(account_devices)) if account_devices else "mobile"
    return random.choice(DEVICE_TYPES)


def _normal_amount(cat: str) -> float:
    base = {
        "grocery": 65, "gas_station": 45, "restaurant": 35, "online_retail": 85,
        "electronics": 250, "travel": 400, "entertainment": 30, "healthcare": 120,
        "utilities": 150, "subscription": 15, "pharmacy": 25, "department_store": 110,
        "online_marketplace": 55, "food_delivery": 28, "ride_share": 18,
    }.get(cat, 50)
    return round(max(1.0, np.random.lognormal(np.log(base), 0.5)), 2)


def generate_transactions(
    n_total: int = 50000,
    fraud_rate: float = 0.025,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic transactions with injected fraud patterns."""
    random.seed(seed)
    np.random.seed(seed)

    n_fraud = int(n_total * fraud_rate)
    n_legit = n_total - n_fraud

    n_accounts = 2000
    accounts = [f"ACC-{i:05d}" for i in range(n_accounts)]

    # Pre-compute per-account profiles
    account_home_country = {a: _country() for a in accounts}
    account_devices: dict[str, set[str]] = {a: {random.choice(DEVICE_TYPES), random.choice(DEVICE_TYPES)} for a in accounts}
    account_avg_amount: dict[str, list[float]] = {a: [] for a in accounts}

    base_time = datetime(2026, 4, 15, 0, 0, 0)

    def _make_legit(idx: int) -> dict:
        account = accounts[idx % n_accounts]
        ts = base_time + timedelta(
            days=random.randint(0, 16),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59),
        )
        cat = random.choice(MERCHANT_CATEGORIES)
        amount = _normal_amount(cat)
        account_avg_amount[account].append(amount)
        return {
            "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
            "timestamp": ts.isoformat(),
            "account_id": account,
            "merchant_category": cat,
            "amount": amount,
            "merchant_country": account_home_country[account] if random.random() < 0.75 else _country(),
            "card_present": random.random() < 0.6,
            "device_type": _device(account_devices[account]),
            "ip_address": _ip(),
            "is_fraud": False,
            "fraud_type": "legitimate",
        }

    legit_rows = [_make_legit(i) for i in range(n_legit)]

    # --- Fraud patterns ---
    fraud_rows: list[dict] = []
    fraud_accounts = random.sample(accounts, min(n_accounts, n_fraud))

    # Pattern 1: Velocity attack (20% of fraud)
    n_velocity = n_fraud // 5
    for i in range(n_velocity):
        account = fraud_accounts[i % len(fraud_accounts)]
        base_ts = base_time + timedelta(days=random.randint(0, 16), hours=random.randint(0, 20))
        for j in range(random.randint(8, 20)):
            ts = base_ts + timedelta(seconds=j * random.randint(3, 12))
            cat = random.choice(["online_retail", "electronics", "online_marketplace"])
            fraud_rows.append({
                "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
                "timestamp": ts.isoformat(),
                "account_id": account,
                "merchant_category": cat,
                "amount": round(random.uniform(20, 500), 2),
                "merchant_country": _country(),
                "card_present": False,
                "device_type": "desktop",
                "ip_address": _ip(),
                "is_fraud": True,
                "fraud_type": "velocity_attack",
            })

    # Pattern 2: Location anomaly (20%)
    n_loc = n_fraud // 5
    loc_idx = 0
    for i in range(n_loc):
        account = fraud_accounts[(n_velocity + i) % len(fraud_accounts)]
        ts1 = base_time + timedelta(days=random.randint(0, 16), hours=random.randint(0, 22))
        c1, c2 = random.sample(COUNTRIES, 2)
        fraud_rows.append({
            "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
            "timestamp": ts1.isoformat(),
            "account_id": account,
            "merchant_category": random.choice(MERCHANT_CATEGORIES),
            "amount": round(random.uniform(30, 200), 2),
            "merchant_country": c1,
            "card_present": True,
            "device_type": _device(account_devices[account]),
            "ip_address": _ip(),
            "is_fraud": True,
            "fraud_type": "location_anomaly",
        })
        # Impossible travel
        fraud_rows.append({
            "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
            "timestamp": (ts1 + timedelta(minutes=5)).isoformat(),
            "account_id": account,
            "merchant_category": random.choice(MERCHANT_CATEGORIES),
            "amount": round(random.uniform(100, 800), 2),
            "merchant_country": c2,
            "card_present": True,
            "device_type": _device(account_devices[account]),
            "ip_address": _ip(),
            "is_fraud": True,
            "fraud_type": "location_anomaly",
        })
        loc_idx += 1

    # Pattern 3: Card-not-present cluster (20%)
    n_cnp = n_fraud // 5
    for i in range(n_cnp):
        account = fraud_accounts[(n_velocity + n_loc + i) % len(fraud_accounts)]
        base_ts = base_time + timedelta(days=random.randint(0, 16), hours=random.randint(0, 22))
        for j in range(random.randint(5, 12)):
            fraud_rows.append({
                "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
                "timestamp": (base_ts + timedelta(minutes=j * random.randint(1, 5))).isoformat(),
                "account_id": account,
                "merchant_category": random.choice(["online_retail", "online_marketplace", "electronics", "subscription"]),
                "amount": round(random.uniform(10, 300), 2),
                "merchant_country": _country(),
                "card_present": False,
                "device_type": random.choice(["desktop", "mobile"]),
                "ip_address": _ip(),
                "is_fraud": True,
                "fraud_type": "cnp_cluster",
            })

    # Pattern 4: Unusual amount (20%)
    n_amt = n_fraud // 5
    for i in range(n_amt):
        account = fraud_accounts[(n_velocity + n_loc + n_cnp + i) % len(fraud_accounts)]
        hist = account_avg_amount.get(account, [50])
        avg = np.mean(hist[-20:]) if hist else 50
        fraud_rows.append({
            "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
            "timestamp": (base_time + timedelta(days=random.randint(0, 16), hours=random.randint(0, 23))).isoformat(),
            "account_id": account,
            "merchant_category": random.choice(["electronics", "travel", "online_retail"]),
            "amount": round(avg * random.uniform(5, 15), 2),
            "merchant_country": _country(),
            "card_present": False,
            "device_type": _device(account_devices[account]),
            "ip_address": _ip(),
            "is_fraud": True,
            "fraud_type": "unusual_amount",
        })

    # Pattern 5: New device (20%)
    n_dev = n_fraud - n_velocity - 2 * n_loc - n_cnp - n_amt
    for i in range(max(n_dev, n_fraud // 5)):
        account = fraud_accounts[(n_velocity + n_loc + n_cnp + n_amt + i) % len(fraud_accounts)]
        fraud_rows.append({
            "transaction_id": f"TXN-{uuid.uuid4().hex[:12].upper()}",
            "timestamp": (base_time + timedelta(days=random.randint(0, 16), hours=random.randint(0, 23))).isoformat(),
            "account_id": account,
            "merchant_category": random.choice(MERCHANT_CATEGORIES),
            "amount": round(random.uniform(50, 500), 2),
            "merchant_country": _country(),
            "card_present": False,
            "device_type": "unknown_device",
            "ip_address": _ip(),
            "is_fraud": True,
            "fraud_type": "new_device",
        })

    # Combine and sort
    all_rows = legit_rows + fraud_rows
    df = pd.DataFrame(all_rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df


def save_data(df: pd.DataFrame, path: str = "data/transactions.csv") -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    df = generate_transactions()
    p = save_data(df)
    print(f"Generated {len(df)} transactions -> {p}")
    print(f"Fraud: {df['is_fraud'].sum()} ({df['is_fraud'].mean()*100:.1f}%)")
    print(df["fraud_type"].value_counts())
