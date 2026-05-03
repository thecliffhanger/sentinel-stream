import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.data_generator import generate_transactions
from src.detector import FraudDetector


def test_train_and_predict():
    df = generate_transactions(n_total=3000, seed=42)
    detector = FraudDetector(model_dir="/tmp/test_sentinel_models")
    results = detector.train(df)
    assert results["report"]["1"]["f1-score"] > 0.3
    assert results["n_train"] > 0


def test_score_transaction():
    df = generate_transactions(n_total=3000, seed=42)
    detector = FraudDetector(model_dir="/tmp/test_sentinel_models_2")
    detector.train(df)
    txn = df.iloc[0].to_dict()
    det = detector.score_transaction(txn, [], 50.0)
    assert 0 <= det.fraud_score <= 1
    assert isinstance(det.is_fraud, bool)
    assert det.fraud_type in ["legitimate", "velocity_attack", "location_anomaly",
                               "cnp_cluster", "unusual_amount", "new_device", "unknown_pattern"]


def test_save_and_load(tmp_path):
    df = generate_transactions(n_total=2000, seed=42)
    detector = FraudDetector(model_dir=str(tmp_path / "models"))
    detector.train(df)
    detector2 = FraudDetector(model_dir=str(tmp_path / "models"))
    assert detector2.load()
    txn = df.iloc[0].to_dict()
    det = detector2.score_transaction(txn, [], 50.0)
    assert 0 <= det.fraud_score <= 1


def test_ensemble_probabilities():
    df = generate_transactions(n_total=2000, seed=42)
    detector = FraudDetector(model_dir="/tmp/test_sentinel_models_3")
    detector.train(df)
    from src.features import FeatureEngineer
    fe = detector.feature_engineer
    X = fe.transform_batch(df)
    probs = detector.predict(X)
    assert (probs >= 0).all() and (probs <= 1).all()
