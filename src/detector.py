"""ML fraud detection engine with ensemble model."""

from __future__ import annotations

import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.features import FeatureEngineer

FRAUD_TYPE_THRESHOLDS = {
    "velocity_attack": 3,       # txn_count_1min >= 3
    "location_anomaly": 1,      # country_changed == 1
    "cnp_cluster": 5,           # txn_count_5min >= 5
    "unusual_amount": 5.0,      # amount > 5x avg (handled externally)
    "new_device": 1,            # is_unknown_device == 1
}


@dataclass
class Detection:
    fraud_score: float
    is_fraud: bool
    fraud_type: str
    confidence: float


class FraudDetector:
    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.feature_engineer = FeatureEngineer()
        self.gb_model: GradientBoostingClassifier | None = None
        self.if_model: IsolationForest | None = None
        self.threshold = 0.5

    def train(self, df: pd.DataFrame, test_size: float = 0.3) -> dict:
        os.makedirs(self.model_dir, exist_ok=True)

        # Engineer features
        X = self.feature_engineer.fit(df).transform_batch(df)
        y = df["is_fraud"].astype(int).values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Gradient Boosted Classifier
        self.gb_model = GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        )
        self.gb_model.fit(X_train, y_train)
        gb_proba = self.gb_model.predict_proba(X_test)[:, 1]

        # Isolation Forest
        self.if_model = IsolationForest(
            n_estimators=100, contamination=0.03, random_state=42
        )
        self.if_model.fit(X_train)
        if_scores = self.if_model.decision_function(X_test)
        if_scores_norm = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-9)

        # Ensemble: average probabilities
        ensemble_score = 0.6 * gb_proba + 0.4 * (1 - if_scores_norm)
        ensemble_pred = (ensemble_score >= self.threshold).astype(int)

        report = classification_report(y_test, ensemble_pred, output_dict=True)
        self._save()

        return {
            "model": "ensemble_gb_if",
            "report": report,
            "n_train": len(X_train),
            "n_test": len(X_test),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        gb_proba = self.gb_model.predict_proba(X)[:, 1]
        if_scores = self.if_model.decision_function(X)
        if_scores_norm = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-9)
        return 0.6 * gb_proba + 0.4 * (1 - if_scores_norm)

    def classify_fraud_type(self, txn: dict, features_row: np.ndarray) -> str:
        """Determine which fraud pattern best matches."""
        feature_names = [
            "cat_enc", "device_enc", "country_enc", "hour", "day_of_week",
            "is_weekend", "is_night", "amount_log", "card_not_present",
            "is_unknown_device", "country_changed",
            "txn_count_1min", "txn_count_5min", "txn_count_1hr",
            "amount_sum_5min", "amount_sum_1hr",
        ]
        feat = dict(zip(feature_names, features_row.flatten().tolist()))

        patterns = []
        if feat["txn_count_1min"] >= 3:
            patterns.append(("velocity_attack", feat["txn_count_1min"] / 10))
        if feat["country_changed"] >= 1:
            patterns.append(("location_anomaly", 0.9))
        if feat["txn_count_5min"] >= 5:
            patterns.append(("cnp_cluster", feat["txn_count_5min"] / 15))
        if feat["is_unknown_device"] >= 1:
            patterns.append(("new_device", 0.8))
        if feat["amount_log"] > np.log1p(feat.get("amount_sum_1hr", 100) + 1) * 2:
            patterns.append(("unusual_amount", 0.7))

        if patterns:
            patterns.sort(key=lambda x: x[1], reverse=True)
            return patterns[0][0]
        return "unknown_pattern"

    def score_transaction(
        self, txn: dict, recent: list[dict], user_avg_amount: float
    ) -> Detection:
        """Score a single transaction in real-time."""
        X = self.feature_engineer.transform_single(txn, recent, user_avg_amount)
        fraud_score = float(self.predict(X)[0])
        is_fraud = fraud_score >= self.threshold
        confidence = min(fraud_score, 1 - fraud_score) * 2  # Distance from threshold

        fraud_type = "legitimate"
        if is_fraud:
            fraud_type = self.classify_fraud_type(txn, X)

        return Detection(
            fraud_score=round(fraud_score, 4),
            is_fraud=is_fraud,
            fraud_type=fraud_type,
            confidence=round(confidence, 4),
        )

    def load(self) -> bool:
        gb_path = os.path.join(self.model_dir, "gb_model.joblib")
        if_path = os.path.join(self.model_dir, "if_model.joblib")
        fe_path = os.path.join(self.model_dir, "feature_engineer.joblib")
        if os.path.exists(gb_path) and os.path.exists(if_path) and os.path.exists(fe_path):
            self.gb_model = joblib.load(gb_path)
            self.if_model = joblib.load(if_path)
            self.feature_engineer = joblib.load(fe_path)
            return True
        return False

    def _save(self):
        joblib.dump(self.gb_model, os.path.join(self.model_dir, "gb_model.joblib"))
        joblib.dump(self.if_model, os.path.join(self.model_dir, "if_model.joblib"))
        joblib.dump(self.feature_engineer, os.path.join(self.model_dir, "feature_engineer.joblib"))


if __name__ == "__main__":
    from src.data_generator import generate_transactions, save_data

    print("Generating data...")
    df = generate_transactions()
    save_data(df)

    print("Training model...")
    detector = FraudDetector()
    results = detector.train(df)
    print(f"Train: {results['n_train']}, Test: {results['n_test']}")
    print(f"F1 (fraud): {results['report']['1']['f1-score']:.3f}")
    print(f"Precision: {results['report']['1']['precision']:.3f}")
    print(f"Recall: {results['report']['1']['recall']:.3f}")
