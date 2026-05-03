"""Feature engineering for fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


class FeatureEngineer:
    def __init__(self):
        self.cat_encoder = LabelEncoder()
        self.merchant_encoder = LabelEncoder()
        self.device_encoder = LabelEncoder()
        self.country_encoder = LabelEncoder()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        self.cat_encoder.fit(df["merchant_category"])
        self.merchant_encoder.fit(df["merchant_category"])
        self.device_encoder.fit(df["device_type"])
        self.country_encoder.fit(df["merchant_country"])
        self.fitted = True
        return self

    def transform_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            self.fit(df)
        df = df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Categorical
        df["cat_enc"] = self.cat_encoder.transform(df["merchant_category"])
        df["device_enc"] = self.device_encoder.transform(df["device_type"])
        df["country_enc"] = self.country_encoder.transform(df["merchant_country"])

        # Time features
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
        df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(int)

        # Per-account rolling features
        df = self._add_rolling_features(df)

        # Amount features
        df["amount_log"] = np.log1p(df["amount"])

        # Behavioral
        df["card_not_present"] = (~df["card_present"]).astype(int)
        df["is_unknown_device"] = (df["device_type"] == "unknown_device").astype(int)

        # Country change
        df["country_changed"] = 0
        for acct in df["account_id"].unique():
            mask = df["account_id"] == acct
            prev = df.loc[mask, "merchant_country"].shift(1)
            df.loc[mask, "country_changed"] = (df.loc[mask, "merchant_country"] != prev).astype(int)

        feature_cols = [
            "cat_enc", "device_enc", "country_enc", "hour", "day_of_week",
            "is_weekend", "is_night", "amount_log", "card_not_present",
            "is_unknown_device", "country_changed",
            "txn_count_1min", "txn_count_5min", "txn_count_1hr",
            "amount_sum_5min", "amount_sum_1hr",
        ]
        return df[feature_cols]

    def transform_single(
        self, txn: dict, recent: list[dict], user_avg_amount: float
    ) -> np.ndarray:
        """Transform a single transaction with recent history for real-time scoring."""
        ts = pd.to_datetime(txn["timestamp"])
        now = ts.timestamp()

        # Count/amount in windows
        recent_ts = [
            (pd.to_datetime(r["timestamp"]).timestamp(), r["amount"])
            for r in recent
        ]

        txn_count_1min = sum(1 for t, _ in recent_ts if now - t <= 60)
        txn_count_5min = sum(1 for t, _ in recent_ts if now - t <= 300)
        txn_count_1hr = sum(1 for t, _ in recent_ts if now - t <= 3600)
        amount_sum_5min = sum(a for t, a in recent_ts if now - t <= 300)
        amount_sum_1hr = sum(a for t, a in recent_ts if now - t <= 3600)

        # Country change
        country_changed = 0
        if recent:
            last = recent[-1]
            if last.get("merchant_country") != txn.get("merchant_country"):
                country_changed = 1

        hour = ts.hour
        day_of_week = ts.weekday()

        try:
            cat_enc = self.cat_encoder.transform([txn["merchant_category"]])[0]
        except ValueError:
            cat_enc = -1
        try:
            device_enc = self.device_encoder.transform([txn["device_type"]])[0]
        except ValueError:
            device_enc = -1
        try:
            country_enc = self.country_encoder.transform([txn["merchant_country"]])[0]
        except ValueError:
            country_enc = -1

        return np.array([[
            cat_enc, device_enc, country_enc, hour, day_of_week,
            int(day_of_week >= 5), int(hour >= 22 or hour <= 5),
            np.log1p(txn["amount"]),
            int(not txn.get("card_present", False)),
            int(txn.get("device_type") == "unknown_device"),
            country_changed,
            txn_count_1min, txn_count_5min, txn_count_1hr,
            amount_sum_5min, amount_sum_1hr,
        ]])

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df["txn_count_1min"] = 0
        df["txn_count_5min"] = 0
        df["txn_count_1hr"] = 0
        df["amount_sum_5min"] = 0.0
        df["amount_sum_1hr"] = 0.0

        for acct in df["account_id"].unique():
            mask = df["account_id"] == acct
            idx = df.index[mask].tolist()
            timestamps = df.loc[idx, "timestamp"].values.astype("datetime64[s]").astype(float)
            amounts = df.loc[idx, "amount"].values

            for i, ix in enumerate(idx):
                t = timestamps[i]
                w1 = timestamps[:i] >= (t - 60)
                w5 = timestamps[:i] >= (t - 300)
                w1h = timestamps[:i] >= (t - 3600)
                df.loc[ix, "txn_count_1min"] = int(w1.sum())
                df.loc[ix, "txn_count_5min"] = int(w5.sum())
                df.loc[ix, "txn_count_1hr"] = int(w1h.sum())
                df.loc[ix, "amount_sum_5min"] = float(amounts[:i][w5].sum())
                df.loc[ix, "amount_sum_1hr"] = float(amounts[:i][w1h].sum())

        return df
