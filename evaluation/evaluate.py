"""Main evaluation of the four models (LSTM, GRU, 1D-CNN ensemble, SVM).

    python evaluate.py            # uses cached predictions if they exist
    python evaluate.py --refresh  # run the models again

Writes results/evaluate/ : summary.csv|json, classification_report_<model>_<split>.txt,
predictions/*.npz (reused by the other scripts) and model_info.json. Also writes
the confusion matrices (results/confusion_matrix/).
"""
import argparse

import pandas as pd
from sklearn.metrics import classification_report

import confusion_matrix as cm_mod
import eval_config as ec
from metrics import bootstrap_accuracy_ci, compute_metrics
from model_zoo import get_predictions
from utils_eval import get_logger, out_dir, safe_name, save_csv, save_json

log = get_logger("evaluate")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-run the models")
    args = ap.parse_args(argv)

    out = out_dir("evaluate")
    preds = get_predictions(("validation", "test"), refresh=args.refresh)
    rows = []
    for split, models in preds.items():
        for name, d in models.items():
            m = compute_metrics(d["y_true"], d["y_pred"], d["proba"])
            lo, hi = bootstrap_accuracy_ci(d["y_true"], d["y_pred"])
            rows.append({"model": name, "split": split, **m,
                         "accuracy_ci_low": lo, "accuracy_ci_high": hi})
            report = classification_report(d["y_true"], d["y_pred"], digits=3,
                                           labels=list(range(ec.N_CLASSES)),
                                           target_names=ec.CLASS_NAMES, zero_division=0)
            (out / f"classification_report_{safe_name(name)}_{split}.txt").write_text(
                report, encoding="utf-8")
    df = pd.DataFrame(rows)
    save_csv(df, out / "summary.csv")
    save_json(rows, out / "summary.json")
    cm_mod.make_all(preds["test"], "test")
    log.info("Evaluation summary:\n%s", df[["model", "split", "accuracy", "precision_macro",
                                             "recall_macro", "f1_macro", "roc_auc_ovr_macro"]]
             .round(4).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
