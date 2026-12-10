
"""Ablation study on the test set.

    python ablation.py [--split test]

Input ablations (no retraining): remove one part of the input and see how much each
model depends on it - left hand, right hand, pose, z coordinate, parts of the
time axis, frame order. A removed hand/pose block is set to 0, which is exactly how
the training data encodes "not detected", so the models have seen that value.

Writes results/ablation/ : ablation_results.csv|json, ablation_drop.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
import data_loader
import eval_config as ec
from model_zoo import build_predictors
from utils_eval import get_logger, out_dir, save_csv, save_fig, save_json

log = get_logger("ablation")


def _zero(*slices):
    def f(X, rng):
        out = X.copy()
        for s in slices:
            out[:, :, s] = 0.0
        return out
    return f


def _no_z(X, rng):
    out = X.copy()
    out[:, :, 2::3] = 0.0
    return out


def _crop(a, b):
    def f(X, rng):
        T = X.shape[1]
        idx = np.round(np.linspace(a * (T - 1), b * (T - 1), T)).astype(int)
        return X[:, idx, :]
    return f


def _shuffle(X, rng):
    out = X.copy()
    for i in range(len(out)):
        out[i] = out[i][rng.permutation(out.shape[1])]
    return out


L, R, P = config.LEFT_HAND_SLICE, config.RIGHT_HAND_SLICE, config.POSE_SLICE

# name: (description, function, stochastic)
ABLATIONS = {
    "full_input": ("nothing removed", lambda X, rng: X, False),
    "no_left_hand": ("left hand set to 0", _zero(L), False),
    "no_right_hand": ("right hand set to 0", _zero(R), False),
    "no_hands": ("both hands set to 0 (pose only)", _zero(L, R), False),
    "no_pose": ("pose (shoulders/elbows/wrists) set to 0", _zero(P), False),
    "no_z": ("z coordinate set to 0 (x,y only)", _no_z, False),
    "first_half_only": ("only first 50% of the sign", _crop(0.0, 0.5), False),
    "second_half_only": ("only last 50% of the sign", _crop(0.5, 1.0), False),
    "middle_half_only": ("only the middle 50% of the sign", _crop(0.25, 0.75), False),
    "shuffled_frames": ("frame order randomised", _shuffle, True),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--seeds", type=int, default=3, help="repeats for random ablations")
    args = ap.parse_args(argv)

    # MODIFIED: Validate seeds to prevent empty stochastic ablation runs.
    if args.seeds < 1:
        ap.error("--seeds must be at least 1")

    out = out_dir("ablation")
    data = data_loader.load_splits()
    X, y = data[args.split]["X"], data[args.split]["y"]
    predictors = build_predictors(val=data["validation"])

    rows = []
    for key, (desc, fn, stochastic) in ABLATIONS.items():
        Xs = [
            fn(X, np.random.default_rng(ec.SEED + k))
            for k in range(args.seeds if stochastic else 1)
        ]

        for name, p in predictors.items():
            res = []
            for Xa in Xs:
                y_pred, _ = p.predict_all(Xa)
                res.append((
                    (y_pred == y).mean(),
                    f1_score(y, y_pred, average="macro", zero_division=0)
                ))

            rows.append({
                "model": name,
                "ablation": key,
                "description": desc,
                "accuracy": float(np.mean([r[0] for r in res])),
                "f1_macro": float(np.mean([r[1] for r in res]))
            })

        log.info("done %s", key)

    df = pd.DataFrame(rows)

    base = df[df["ablation"] == "full_input"].set_index("model")["accuracy"]
    df["accuracy_drop"] = df.apply(
        lambda r: base[r["model"]] - r["accuracy"], axis=1
    )

    save_csv(df, out / "ablation_results.csv")

    # MODIFIED: Save input ablation results only; no SVM retraining.
    save_json({"input_ablations": rows}, out / "ablation_results.json")

    sub = df[df["ablation"] != "full_input"]
    names = list(predictors)
    keys = list(sub["ablation"].unique())

    fig, ax = plt.subplots(figsize=(13, 5))
    w = 0.8 / max(len(names), 1)

    for k, n in enumerate(names):
        vals = sub[sub["model"] == n].set_index("ablation").loc[
            keys, "accuracy_drop"
        ]
        ax.bar(np.arange(len(keys)) + k * w, vals, w, label=n)

    ax.set_xticks(np.arange(len(keys)) + 0.4 - w / 2)
    ax.set_xticklabels(keys, rotation=30, ha="right")
    ax.set_ylabel("accuracy drop vs full input")
    ax.set_title("Input ablation (bigger bar = model depends more on it)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_fig(fig, out / "ablation_drop.png")

    log.info(
        "Ablation (accuracy):\n%s",
        df.pivot(index="ablation", columns="model", values="accuracy")
        .round(4).to_string()
    )

    return df


if __name__ == "__main__":
    main()
