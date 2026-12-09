"""Error analysis of the four models on the test set.

    python error_analysis.py

Looks at: worst classes, most confused pairs, errors vs hand-frame quality, errors per
participant, confidence of wrong predictions (calibration), and agreement between models.

Writes results/error_analysis/ (csv + png).
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import confusion_matrix as cm_mod
import eval_config as ec
from metrics import expected_calibration_error, per_class_report, per_group_accuracy
from model_zoo import get_predictions
from utils_eval import get_logger, out_dir, safe_name, save_csv, save_fig

log = get_logger("error_analysis")

HAND_BINS = [(0, 5, "<5"), (5, 10, "5-9"), (10, 20, "10-19"), (20, 10 ** 9, ">=20")]


def accuracy_by_hand_frames(d):
    rows = []
    for lo, hi, label in HAND_BINS:
        m = (d["hand_frames"] >= lo) & (d["hand_frames"] < hi)
        rows.append({"hand_frames_bin": label, "n": int(m.sum()),
                     "accuracy": float((d["y_true"][m] == d["y_pred"][m]).mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def confidence_summary(d):
    conf = d["proba"].max(axis=1)
    ok = d["y_pred"] == d["y_true"]
    return {"mean_conf_correct": float(conf[ok].mean()),
            "mean_conf_wrong": float(conf[~ok].mean()) if (~ok).any() else np.nan,
            "ece": expected_calibration_error(d["proba"], d["y_true"])}


def main():
    out = out_dir("error_analysis")
    test = get_predictions(("test",))["test"]
    names = list(test)
    ref = test[names[0]]
    y, hf, groups = ref["y_true"], ref["hand_frames"], ref["groups"]

    # ---- per model
    hand_rows, conf_rows, part_rows = [], [], []
    for n in names:
        d = test[n]
        report = per_class_report(d["y_true"], d["y_pred"]).sort_values("f1")
        save_csv(report, out / f"worst_classes_{safe_name(n)}.csv")
        save_csv(cm_mod.top_confusions(cm_mod.compute_cm(d["y_true"], d["y_pred"])),
                 out / f"top_confusions_{safe_name(n)}.csv")
        h = accuracy_by_hand_frames(d)
        h.insert(0, "model", n)
        hand_rows.append(h)
        conf_rows.append({"model": n, **confidence_summary(d)})
        p = per_group_accuracy(d["y_true"], d["y_pred"], d["groups"])
        p.insert(0, "model", n)
        part_rows.append(p)
        rho, pval = spearmanr(d["hand_frames"], (d["y_pred"] == d["y_true"]).astype(float))
        conf_rows[-1].update(spearman_handframes_vs_correct=float(rho), spearman_p=float(pval))
    hand_df = pd.concat(hand_rows, ignore_index=True)
    part_df = pd.concat(part_rows, ignore_index=True)
    conf_df = pd.DataFrame(conf_rows)
    save_csv(hand_df, out / "accuracy_by_hand_frames.csv")
    save_csv(part_df, out / "accuracy_by_participant.csv")
    save_csv(conf_df, out / "confidence_and_calibration.csv")

    # ---- agreement between models
    correct = {n: test[n]["y_pred"] == y for n in names}
    C = np.stack([correct[n] for n in names])
    votes = np.stack([test[n]["y_pred"] for n in names])
    majority = np.array([np.bincount(votes[:, i], minlength=ec.N_CLASSES).argmax()
                         for i in range(votes.shape[1])])
    agree = {"all_models_correct": float(C.all(0).mean()),
             "all_models_wrong": float((~C).all(0).mean()),
             "at_least_one_correct (oracle)": float(C.any(0).mean()),
             "majority_vote_accuracy": float((majority == y).mean())}
    for n in names:
        agree[f"only_{n}_correct"] = float((C[names.index(n)] & (C.sum(0) == 1)).mean())
    save_csv(pd.DataFrame([agree]), out / "model_agreement.csv")
    jac = pd.DataFrame(index=names, columns=names, dtype=float)
    for a, b in itertools.product(names, repeat=2):
        ea, eb = ~correct[a], ~correct[b]
        jac.loc[a, b] = (ea & eb).sum() / max((ea | eb).sum(), 1)
    save_csv(jac.reset_index(names="model"), out / "error_overlap_jaccard.csv")

    # hardest samples: wrong in every model
    hard = np.where((~C).all(0))[0]
    rows = []
    for i in hard:
        r = {"sequence_id": int(ref["sequence_ids"][i]), "participant": int(groups[i]),
             "true_word": ec.CLASS_NAMES[y[i]], "hand_frames": int(hf[i])}
        for n in names:
            r[f"pred_{n}"] = ec.CLASS_NAMES[test[n]["y_pred"][i]]
        rows.append(r)
    save_csv(pd.DataFrame(rows), out / "hardest_samples.csv")

    # class quality vs share of low-hand-frame samples (README: some words have many <10)
    cls = pd.DataFrame({"class": ec.CLASS_NAMES,
                        "share_hand_frames_lt10": [float((hf[y == c] < 10).mean()) for c in range(ec.N_CLASSES)]})
    for n in names:
        cls[f"recall_{n}"] = [float((test[n]["y_pred"][y == c] == c).mean()) for c in range(ec.N_CLASSES)]
    save_csv(cls, out / "class_recall_vs_low_hand_share.csv")

    # ---- figures
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    labels = [b[2] for b in HAND_BINS]
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        sub = hand_df[hand_df["model"] == n]
        axes[0].bar(np.arange(len(labels)) + k * w, sub["accuracy"], w, label=n)
    axes[0].set_xticks(np.arange(len(labels)) + 0.4 - w / 2)
    axes[0].set_xticklabels([f"{l}\n(n={int(v)})" for l, v in
                             zip(labels, hand_df[hand_df["model"] == names[0]]["n"])])
    axes[0].set_title("Accuracy vs frames with a detected hand")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8)
    pids = sorted(part_df["participant"].unique())
    for k, n in enumerate(names):
        sub = part_df[part_df["model"] == n].set_index("participant").loc[pids]
        axes[1].bar(np.arange(len(pids)) + k * w, sub["accuracy"], w, label=n)
    axes[1].set_xticks(np.arange(len(pids)) + 0.4 - w / 2)
    axes[1].set_xticklabels([str(p) for p in pids])
    axes[1].set_title("Accuracy per test participant")
    axes[1].set_ylim(0, 1)
    edges = np.linspace(0, 1, 11)
    for n in names:
        conf = test[n]["proba"].max(1)
        ok = (test[n]["y_pred"] == y).astype(float)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() >= 5:
                xs.append(conf[m].mean())
                ys.append(ok[m].mean())
        axes[2].plot(xs, ys, marker="o", label=n)
    axes[2].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[2].set_xlabel("confidence")
    axes[2].set_ylabel("accuracy")
    axes[2].set_title("Reliability diagram")
    save_fig(fig, out / "error_analysis.png")

    log.info("Hardest samples (wrong in all models): %d of %d", len(hard), len(y))
    log.info("Agreement: %s", {k: round(v, 4) for k, v in agree.items()})
    log.info("Accuracy by hand frames:\n%s", hand_df.round(4).to_string(index=False))
    return hand_df


if __name__ == "__main__":
    main()
