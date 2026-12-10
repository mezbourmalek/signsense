"""Metrics for all four models (accuracy, precision, recall, F1, ROC-AUC, ...).

Run on its own:  python metrics.py
Writes results/metrics/metrics_results.csv|json and per-class tables.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score,
                             top_k_accuracy_score)

import eval_config as ec
from model_zoo import get_predictions
from utils_eval import get_logger, out_dir, safe_name, save_csv, save_json

log = get_logger("metrics")


def expected_calibration_error(proba, y_true, n_bins=15):
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(y_true, y_pred, proba=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(ec.N_CLASSES))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average="macro", zero_division=0)
    out = {"n_samples": int(len(y_true)),
           "accuracy": accuracy_score(y_true, y_pred),
           "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
           "precision_macro": p, "recall_macro": r, "f1_macro": f,
           "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
           "cohen_kappa": cohen_kappa_score(y_true, y_pred),
           "mcc": matthews_corrcoef(y_true, y_pred)}
    if proba is not None:
        pr = np.asarray(proba, dtype=np.float64)
        pr = pr / pr.sum(axis=1, keepdims=True)
        try:
            out["roc_auc_ovr_macro"] = roc_auc_score(y_true, pr, multi_class="ovr",
                                                     average="macro", labels=labels)
        except ValueError:
            out["roc_auc_ovr_macro"] = np.nan
        try:
            out["top3_accuracy"] = top_k_accuracy_score(y_true, pr, k=3, labels=labels)
            out["log_loss"] = log_loss(y_true, np.clip(pr, 1e-12, 1), labels=labels)
        except ValueError:
            out["top3_accuracy"] = out["log_loss"] = np.nan
        out["ece"] = expected_calibration_error(pr, y_true)
    return out


def bootstrap_accuracy_ci(y_true, y_pred, n_boot=1000, seed=ec.SEED):
    """95% CI over samples. Note: ignores that samples of one participant are correlated."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    acc = (np.asarray(y_true)[idx] == np.asarray(y_pred)[idx]).mean(axis=1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def per_class_report(y_true, y_pred):
    labels = list(range(ec.N_CLASSES))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": ec.CLASS_NAMES, "precision": p, "recall": r, "f1": f, "support": s})


def per_group_accuracy(y_true, y_pred, groups):
    rows = [{"participant": int(g), "n": int((groups == g).sum()),
             "accuracy": float((y_true[groups == g] == y_pred[groups == g]).mean())}
            for g in np.unique(groups)]
    return pd.DataFrame(rows)


def main():
    out = out_dir("metrics")
    preds = get_predictions(("validation", "test"))
    rows = []
    for split, models in preds.items():
        for name, d in models.items():
            m = compute_metrics(d["y_true"], d["y_pred"], d["proba"])
            lo, hi = bootstrap_accuracy_ci(d["y_true"], d["y_pred"])
            rows.append({"model": name, "split": split, **m,
                         "accuracy_ci_low": lo, "accuracy_ci_high": hi})
            save_csv(per_class_report(d["y_true"], d["y_pred"]),
                     out / f"per_class_{safe_name(name)}_{split}.csv")
            save_csv(per_group_accuracy(d["y_true"], d["y_pred"], d["groups"]),
                     out / f"per_participant_{safe_name(name)}_{split}.csv")
    df = pd.DataFrame(rows)
    save_csv(df, out / "metrics_results.csv")
    save_json(rows, out / "metrics_results.json")
    log.info("Saved metrics to %s\n%s", out,
             df[["model", "split", "accuracy", "f1_macro", "roc_auc_ovr_macro"]].round(4).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
