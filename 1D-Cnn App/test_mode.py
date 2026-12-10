"""Live test session: show a target word, record what the model predicted, save CSV.

CSV columns: target, predicted, confidence, signer, timestamp
Output goes to live_test_results/ (ignored by git: share the CSV via Drive).
"""
import csv
import os
import random
from datetime import datetime


class TestSession:
    def __init__(self, labels, signer="signer1", out_dir="live_test_results"):
        self.labels = list(labels)
        self.signer = signer
        self.rows = []
        os.makedirs(out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(out_dir, f"live_test_{signer}_{stamp}.csv")
        self._queue = []
        self.target = self._next_target()

    def _next_target(self):
        # shuffle all words, then go through them (each word tested equally)
        if not self._queue:
            self._queue = self.labels[:]
            random.shuffle(self._queue)
        return self._queue.pop()

    def record(self, predicted, confidence):
        self.rows.append({
            "target": self.target,
            "predicted": predicted,
            "confidence": f"{confidence:.3f}",
            "signer": self.signer,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })
        self.save()
        self.target = self._next_target()

    def accuracy(self):
        if not self.rows:
            return 0.0
        ok = sum(r["target"] == r["predicted"] for r in self.rows)
        return ok / len(self.rows)

    def save(self):
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f, fieldnames=["target", "predicted", "confidence", "signer", "timestamp"])
            w.writeheader()
            w.writerows(self.rows)
