"""Confusion matrices (counts + row-normalised) and the most confused word pairs.

Run on its own:  python confusion_matrix.py
Writes results/confusion_matrix/
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

import eval_config as ec
from model_zoo import get_predictions
from utils_eval import get_logger, out_dir, safe_name, save_csv, save_fig
import matplotlib.pyplot as plt

log = get_logger("confusion_matrix")


def compute_cm(y_true, y_pred):
    return sk_confusion_matrix(y_true, y_pred, labels=list(range(ec.N_CLASSES)))


def _draw(ax, cm, title, annotate=True):
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(len(ec.CLASS_NAMES)))
    ax.set_yticks(range(len(ec.CLASS_NAMES)))
    ax.set_xticklabels(ec.CLASS_NAMES, rotation=90, fontsize=7)
    ax.set_yticklabels(ec.CLASS_NAMES, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if annotate:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.5 else "black")
    return im


def top_confusions(cm, k=15):
    rows = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                total = cm[i].sum()
                rows.append({
                    "true": ec.CLASS_NAMES[i],
                    "predicted": ec.CLASS_NAMES[j],
                    "count": int(cm[i, j]),
                    "rate_of_true_class": cm[i, j] / total if total > 0 else 0.0
                })

    # MODIFIED: Handle the case where there are no misclassifications.
    if not rows:
        return pd.DataFrame(columns=[
            "true", "predicted", "count", "rate_of_true_class"
        ])

    return pd.DataFrame(rows).sort_values(
        "count", ascending=False
    ).head(k).reset_index(drop=True)


def make_all(models, split="test", out=None):
    """models: {name: dict(y_true, y_pred, ...)} for one split."""
    out = out or out_dir("confusion_matrix")
    names = list(models)
    for name, d in models.items():
        cm = compute_cm(d["y_true"], d["y_pred"])
        save_csv(pd.DataFrame(cm, index=ec.CLASS_NAMES, columns=ec.CLASS_NAMES).reset_index(names="true"),
                 out / f"cm_{safe_name(name)}_{split}.csv")
        save_csv(top_confusions(cm), out / f"top_confusions_{safe_name(name)}_{split}.csv")
        fig, ax = plt.subplots(figsize=(7, 6))
        im = _draw(ax, cm, f"{name} - {split} (row-normalised, counts shown)")
        fig.colorbar(im, ax=ax, fraction=0.046)
        save_fig(fig, out / f"cm_{safe_name(name)}_{split}.png")
    if names:
        cols = 2 if len(names) > 1 else 1
        rows = int(np.ceil(len(names) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6.2 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, name in zip(axes.ravel(), names):
            ax.axis("on")
            _draw(ax, compute_cm(models[name]["y_true"], models[name]["y_pred"]), name,
                  annotate=False)
        fig.suptitle(f"Confusion matrices - {split}")
        save_fig(fig, out / f"cm_all_models_{split}.png")
    log.info("Confusion matrices saved to %s", out)


def main():
    preds = get_predictions(("test",))
    make_all(preds["test"], "test")


if __name__ == "__main__":
    main()
