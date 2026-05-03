"""Real-time transaction stream simulator."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from typing import Iterator

from src.detector import Detection, FraudDetector


@dataclass
class StreamEvent:
    transaction: dict
    detection: Detection | None = None


class TransactionStream:
    def __init__(self, csv_path: str = "data/transactions.csv"):
        self.csv_path = csv_path
        self.transactions: list[dict] = []
        self.account_history: dict[str, list[dict]] = {}
        self.account_amounts: dict[str, list[float]] = {}

    def load(self):
        with open(self.csv_path, "r") as f:
            reader = csv.DictReader(f)
            self.transactions = list(reader)
        # Precompute account amounts from data (for unusual_amount detection)
        for txn in self.transactions:
            acct = txn["account_id"]
            self.account_amounts.setdefault(acct, []).append(float(txn["amount"]))

    def stream(
        self,
        detector: FraudDetector,
        speed: float = 1.0,
        batch_size: int = 5,
    ) -> Iterator[list[StreamEvent]]:
        """Yield batches of stream events. speed=1 means real-time-ish delays."""
        base_time = 0.0
        for i in range(0, len(self.transactions), batch_size):
            batch = self.transactions[i : i + batch_size]
            events: list[StreamEvent] = []

            for txn in batch:
                acct = txn["account_id"]
                recent = self.account_history.get(acct, [])
                avg_amt = (
                    sum(self.account_amounts.get(acct, [50])[-50:]) /
                    max(len(self.account_amounts.get(acct, [50])[-50:]), 1)
                )

                # Score
                detection = detector.score_transaction(txn, recent, avg_amt)

                events.append(StreamEvent(transaction=txn, detection=detection))

                # Update history
                self.account_history.setdefault(acct, []).append(txn)

            yield events

            # Delay to simulate real-time
            if speed > 0:
                delay = max(0.01, batch_size * 0.05 / speed)
                time.sleep(delay)

    def reset(self):
        self.account_history.clear()
