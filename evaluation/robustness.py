"""Robustness of the four models to input perturbations (test set, no retraining).

    python robustness.py [--split test] [--seeds 3]

Perturbations (each at several severities): gaussian noise, rotation, scale, shift,
speed change, hand dropout (missing detections), frame drop, left-right mirror.
Uses the transformations of the project's augment.py where they exist.

Writes results/robustness/ : robustness_results.csv|json, robustness_summary.csv,
robustness_curves.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
import data_loader
import eval_config as ec
from augment import add_noise, change_speed, rotate, scale, shift
from model_zoo import build_predictors
from utils_eval import get_logger, out_dir, save_csv, save_fig, save_json

log = get_logger("robustness")


def _each(fn, X):
    return np.stack([fn(s) for s in X]).astype(np.float32)


def p_noise(X, level, rng):
    return _each(lambda s: add_noise(s, level, rng), X)


def p_rotation(X, level, rng):
    return _each(lambda s: rotate(s, level * rng.choice([-1.0, 1.0])), X)


def p_scale(X, level, rng):
    return _each(lambda s: scale(s, level), X)


def p_shift(X, level, rng):
    def f(s):
        v = rng.normal(size=3)
        return shift(s, v / np.linalg.norm(v) * level)
    return _each(f, X)


def p_speed(X, level, rng):
    return _each(lambda s: change_speed(s, level), X)


def p_hand_dropout(X, level, rng):
    """Each hand is lost (set to 0) independently in a fraction `level` of frames."""
    out = X.copy()
    N, T, _ = X.shape
    for block in (config.LEFT_HAND_SLICE, config.RIGHT_HAND_SLICE):
        lost = rng.random((N, T)) < level
        view = out[:, :, block]
        view[lost] = 0.0
    return out


def p_frame_drop(X, level, rng):
    """Remove a fraction of frames at random, then resample back to 30 (nearest)."""
    N, T, _ = X.shape
    out = np.empty_like(X)
    for i in range(N):
        keep = np.sort(rng.choice(T, size=max(2, int(round(T * (1 - level)))), replace=False))
        pos = np.round(np.linspace(0, len(keep) - 1, T)).astype(int)
        out[i] = X[i][keep][pos]
    return out


def p_mirror(X, level, rng):
    """Left-handed signer / mirrored camera: swap hands and pose pairs, flip x."""
    out = X.copy()
    out[:, :, config.LEFT_HAND_SLICE] = X[:, :, config.RIGHT_HAND_SLICE]
    out[:, :, config.RIGHT_HAND_SLICE] = X[:, :, config.LEFT_HAND_SLICE]
    N, T, _ = X.shape
    pose = X[:, :, config.POSE_SLICE].reshape(N, T, 6, 3)[:, :, [1, 0, 3, 2, 5, 4], :]
    out[:, :, config.POSE_SLICE] = pose.reshape(N, T, 18)
    out[:, :, 0::3] *= -1.0
    return out


# name: (levels, function, level meaning, stochastic)
PERTURBATIONS = {
    "gaussian_noise": ([0.005, 0.01, 0.02, 0.05, 0.1], p_noise, "sigma (shoulder widths)", True),
    "rotation": ([5, 10, 20, 30], p_rotation, "max degrees (random sign)", True),
    "scale": ([0.8, 0.9, 1.1, 1.2], p_scale, "factor", False),
    "shift": ([0.05, 0.1, 0.2, 0.3], p_shift, "magnitude (shoulder widths)", True),
    "speed": ([0.6, 0.8, 1.25, 1.6], p_speed, "factor", False),
    "hand_dropout": ([0.1, 0.2, 0.3, 0.5], p_hand_dropout, "fraction of frames lost", True),
    "frame_drop": ([0.1, 0.2, 0.3, 0.5], p_frame_drop, "fraction of frames removed", True),
    "mirror": ([1], p_mirror, "applied", False),
}


def _score(pred, X, y):
    y_pred, _ = pred.predict_all(X)
    return float((y_pred == y).mean()), float(f1_score(y, y_pred, average="macro", zero_division=0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--seeds", type=int, default=3, help="repeats for random perturbations")
    args = ap.parse_args(argv)
    if args.seeds < 1:
        ap.error("--seeds must be at least 1")

    out = out_dir("robustness")
    data = data_loader.load_splits()
    X, y = data[args.split]["X"], data[args.split]["y"]
    predictors = build_predictors(val=data["validation"])

    rows = []
    for name, p in predictors.items():
        acc, f1 = _score(p, X, y)
        rows.append({"model": name, "perturbation": "clean", "level": 0, "acc_mean": acc,
                     "acc_std": 0.0, "f1_mean": f1})
    clean = {r["model"]: r["acc_mean"] for r in rows}

    for pert, (levels, fn, _, stochastic) in PERTURBATIONS.items():
        for level in levels:
            n_rep = args.seeds if stochastic else 1
            Xps = [fn(X, level, np.random.default_rng(ec.SEED + k)) for k in range(n_rep)]
            for name, p in predictors.items():
                res = [_score(p, Xp, y) for Xp in Xps]
                acc = np.array([r[0] for r in res])
                rows.append({"model": name, "perturbation": pert, "level": level,
                             "acc_mean": acc.mean(), "acc_std": acc.std(),
                             "f1_mean": float(np.mean([r[1] for r in res]))})
            log.info("done %s level=%s", pert, level)

    df = pd.DataFrame(rows)
    df["acc_drop_vs_clean"] = df.apply(lambda r: clean[r["model"]] - r["acc_mean"], axis=1)
    df["retention"] = df.apply(lambda r: r["acc_mean"] / clean[r["model"]], axis=1)
    save_csv(df, out / "robustness_results.csv")
    save_json(df.to_dict("records"), out / "robustness_results.json")

    pert_df = df[df["perturbation"] != "clean"]
    summary = (pert_df.groupby("model")
               .agg(mean_accuracy=("acc_mean", "mean"), mean_retention=("retention", "mean"),
                    worst_accuracy=("acc_mean", "min"))
               .reset_index().sort_values("mean_retention", ascending=False))
    worst = pert_df.loc[pert_df.groupby("model")["acc_mean"].idxmin(), ["model", "perturbation", "level"]]
    summary = summary.merge(worst.rename(columns={"perturbation": "worst_perturbation",
                                                  "level": "worst_level"}), on="model")
    save_csv(summary, out / "robustness_summary.csv")

    names = list(PERTURBATIONS)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, pert in zip(axes.ravel(), names):
        sub = pert_df[pert_df["perturbation"] == pert]
        for model, g in sub.groupby("model"):
            g = g.sort_values("level")
            if len(g) == 1:
                ax.scatter(g["level"], g["acc_mean"], label=model)
            else:
                ax.errorbar(g["level"], g["acc_mean"], yerr=g["acc_std"], marker="o", label=model)
        ax.set_title(pert)
        ax.set_xlabel(PERTURBATIONS[pert][2], fontsize=8)
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    save_fig(fig, out / "robustness_curves.png")
    log.info("Robustness summary:\n%s", summary.round(4).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
