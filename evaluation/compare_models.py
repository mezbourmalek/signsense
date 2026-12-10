"""Comparison table between the four models.

    python compare_models.py

Writes results/compare_models/ : comparison_table.csv|md, mcnemar_pvalues.csv,
per_class_f1.csv, model_comparison.png, per_class_f1_heatmap.png
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import eval_config as ec
from metrics import bootstrap_accuracy_ci, compute_metrics, per_class_report
from model_zoo import get_predictions
from utils_eval import (df_to_markdown, get_logger, out_dir, save_csv, save_fig)

log = get_logger("compare_models")


def mcnemar_exact(correct_a, correct_b):
    b = int((correct_a & ~correct_b).sum())  # A right, B wrong
    c = int((~correct_a & correct_b).sum())  # A wrong, B right
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return b, c, p


def main():
    out = out_dir("compare_models")
    preds = get_predictions(("validation", "test"))
    test, val = preds["test"], preds["validation"]
    names = list(test)

    bench = out.parent / "benchmark" / "benchmark_results.csv"
    bench_df = pd.read_csv(bench).set_index("model") if bench.exists() else None

    rows = []
    for n in names:
        d = test[n]
        m = compute_metrics(d["y_true"], d["y_pred"], d["proba"])
        lo, hi = bootstrap_accuracy_ci(d["y_true"], d["y_pred"])
        v = compute_metrics(val[n]["y_true"], val[n]["y_pred"], val[n]["proba"])
        row = {"model": n, "test_accuracy": m["accuracy"], "acc_ci95": f"{lo:.3f}-{hi:.3f}",
               "precision_macro": m["precision_macro"], "recall_macro": m["recall_macro"],
               "f1_macro": m["f1_macro"], "roc_auc": m.get("roc_auc_ovr_macro", np.nan),
               "top3_acc": m.get("top3_accuracy", np.nan), "mcc": m["mcc"],
               "val_accuracy": v["accuracy"], "val_minus_test": v["accuracy"] - m["accuracy"]}
        if bench_df is not None and n in bench_df.index:
            row["latency_ms_per_sample"] = bench_df.loc[n, "latency_ms_bs1_median"]
            row["params"] = bench_df.loc[n, "n_params"]
            row["size_mb"] = bench_df.loc[n, "size_mb"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    save_csv(table, out / "comparison_table.csv")
    (out / "comparison_table.md").write_text(df_to_markdown(table), encoding="utf-8")

    # pairwise McNemar (same test samples, paired)
    pv = pd.DataFrame(index=names, columns=names, dtype=float)
    detail = []
    for a, b in itertools.combinations(names, 2):
        ca = test[a]["y_pred"] == test[a]["y_true"]
        cb = test[b]["y_pred"] == test[b]["y_true"]
        n_ab, n_ba, p = mcnemar_exact(ca, cb)
        pv.loc[a, b] = pv.loc[b, a] = p
        detail.append({"model_a": a, "model_b": b, "a_right_b_wrong": n_ab,
                       "a_wrong_b_right": n_ba, "p_value": p})
    save_csv(pv.reset_index(names="model"), out / "mcnemar_pvalues.csv")
    save_csv(pd.DataFrame(detail), out / "mcnemar_details.csv")

    # per-class F1
    f1 = pd.DataFrame({n: per_class_report(test[n]["y_true"], test[n]["y_pred"])["f1"].values
                       for n in names}, index=ec.CLASS_NAMES)
    save_csv(f1.reset_index(names="class"), out / "per_class_f1.csv")

    # figures
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(table))
    acc = table["test_accuracy"].values
    ci = np.array([[float(s.split("-")[0]), float(s.split("-")[1])] for s in table["acc_ci95"]])
    ax.bar(x - 0.2, acc, 0.4, yerr=[acc - ci[:, 0], ci[:, 1] - acc], capsize=3, label="Accuracy (95% CI)")
    ax.bar(x + 0.2, table["f1_macro"], 0.4, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(table["model"])
    ax.set_ylim(max(0, min(acc.min(), table["f1_macro"].min()) - 0.1), 1.0)
    ax.set_title("Test-set comparison (participant-based split)")
    ax.legend()
    save_fig(fig, out / "model_comparison.png")

    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(names), 7))
    im = ax.imshow(f1.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(ec.CLASS_NAMES)))
    ax.set_yticklabels(ec.CLASS_NAMES)
    for i in range(f1.shape[0]):
        for j in range(f1.shape[1]):
            ax.text(j, i, f"{f1.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if f1.values[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Per-class F1 (test)")
    save_fig(fig, out / "per_class_f1_heatmap.png")

    log.info("Model comparison (test):\n%s", table.round(4).to_string(index=False))
    return table


if __name__ == "__main__":
    main()
