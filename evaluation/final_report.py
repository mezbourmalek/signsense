"""Builds results/final_report/final_report.md from the results of the other scripts.

    python final_report.py

Sections: 1 Model comparison, 2 Results, 3 Error analysis, 4 Visualisation,
5 Robustness and ablation, 6 Data limitations. A section whose script has not been
run yet says so instead of failing. Run run_all.py first (or the scripts one by one).
"""
import datetime
import os

import pandas as pd

import eval_config as ec
from utils_eval import df_to_markdown, get_logger, out_dir

log = get_logger("final_report")
R = ec.RESULTS_DIR


def _csv(*parts):
    p = R.joinpath(*parts)
    return pd.read_csv(p) if p.exists() else None


def _table(df, cols=None, n=None):
    if df is None:
        return "_Not available - run the corresponding script first._"
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    return df_to_markdown(df.head(n) if n else df)


def _img(report_dir, *parts, caption=""):
    p = R.joinpath(*parts)
    if not p.exists():
        return ""
    rel = os.path.relpath(p, report_dir).replace("\\", "/")
    return f"![{caption}]({rel})\n\n*{caption}*\n"


def main():
    rd = out_dir("final_report")
    comp = _csv("compare_models", "comparison_table.csv")
    summ = _csv("evaluate", "summary.csv")
    mc = _csv("compare_models", "mcnemar_details.csv")
    bench = _csv("benchmark", "benchmark_results.csv")
    hand = _csv("error_analysis", "accuracy_by_hand_frames.csv")
    conf = _csv("error_analysis", "confidence_and_calibration.csv")
    agree = _csv("error_analysis", "model_agreement.csv")
    hard = _csv("error_analysis", "hardest_samples.csv")
    rob = _csv("robustness", "robustness_summary.csv")
    abl = _csv("ablation", "ablation_results.csv")
    spl = _csv("split_comparison", "split_comparison_summary.csv")
    overlap = _csv("split_comparison", "split_overlap.csv")

    L = ["# SignSense - Final Evaluation Report", "",
         f"Generated: {datetime.date.today().isoformat()}  ", "Models: LSTM, GRU, 1D-CNN (5-seed ensemble), SVM  ",
         "Split: participant-based (15 train / 3 validation / 3 test participants, `splits/split.json`)", ""]

    # ---- 1
    L += ["## 1. Model Comparison", "", "Test set, sorted by macro F1. CI = 95% bootstrap over samples.", "",
          _table(comp), ""]
    if comp is not None and len(comp):
        best = comp.iloc[0]
        L += [f"**Best by macro F1:** {best['model']} (accuracy {best['test_accuracy']:.4f}, "
              f"macro F1 {best['f1_macro']:.4f}).", ""]
    if mc is not None:
        sig = mc[mc["p_value"] < 0.05]
        L += ["**Paired comparison (exact McNemar, same test samples):**", ""]
        L += [f"- {r.model_a} vs {r.model_b}: p = {r.p_value:.4f} "
              f"({'significant' if r.p_value < 0.05 else 'not significant'} at 0.05)"
              for r in mc.itertuples()]
        L += ["", f"{len(sig)} of {len(mc)} pairs differ significantly. Only 3 test participants "
                  "were used, so treat small differences with care.", ""]
    if bench is not None:
        L += ["**Speed and size:**", "", _table(bench), ""]
    L += [_img(rd, "compare_models", "model_comparison.png", caption="Test accuracy and macro F1")]

    # ---- 2
    L += ["## 2. Results", ""]
    L += ["### Validation and test metrics", "",
          _table(summ, ["model", "split", "accuracy", "precision_macro", "recall_macro", "f1_macro",
                        "roc_auc_ovr_macro", "top3_accuracy", "mcc", "ece"]), ""]
    if spl is not None:
        L += ["### Random split vs participant split", "",
              "Same architecture and recipe, retrained on each split. A higher score on the "
              "random split means the model benefits from seeing the same people in training "
              "(data leakage), not that it is better.", "", _table(spl), ""]
        if overlap is not None:
            L += [_table(overlap), ""]
        L += [_img(rd, "split_comparison", "split_comparison.png", caption="Random vs participant split")]
    else:
        L += ["### Random split vs participant split", "", "_Not available - run split_comparison.py._", ""]
    L += ["Per-class reports: `results/evaluate/classification_report_<model>_<split>.txt`; "
          "per-class tables: `results/metrics/`.", ""]

    # ---- 3
    L += ["## 3. Error Analysis", ""]
    if hand is not None:
        wide = hand.pivot(index="hand_frames_bin", columns="model", values="accuracy").reset_index()
        L += ["### Accuracy vs frames with a detected hand", "", _table(wide), ""]
    if conf is not None:
        L += ["### Confidence of correct vs wrong predictions", "", _table(conf), ""]
    if agree is not None:
        L += ["### Agreement between models", "", _table(agree.T.reset_index().rename(
            columns={"index": "measure", 0: "share_of_test_samples"})), ""]
    if hard is not None:
        L += [f"**{len(hard)} test samples are misclassified by every model** "
              "(see `results/error_analysis/hardest_samples.csv`).", ""]
    L += ["Most confused word pairs per model: `results/error_analysis/top_confusions_<model>.csv`.", "",
          _img(rd, "error_analysis", "error_analysis.png",
               caption="Accuracy by hand-frame count, per participant, reliability diagram")]

    # ---- 4
    L += ["## 4. Visualisation", "",
          _img(rd, "confusion_matrix", "cm_all_models_test.png", caption="Confusion matrices, test set"),
          _img(rd, "compare_models", "per_class_f1_heatmap.png", caption="Per-class F1, test set"),
          _img(rd, "benchmark", "benchmark.png", caption="Latency, size and accuracy vs latency"),
          _img(rd, "robustness", "robustness_curves.png", caption="Accuracy under perturbations"),
          _img(rd, "ablation", "ablation_drop.png", caption="Accuracy drop per input ablation")]

    # ---- 5
    L += ["## 5. Robustness and Ablation", ""]
    if rob is not None:
        L += ["### Robustness (mean over all perturbations)", "", _table(rob), ""]
    if abl is not None:
        L += ["### Ablation (accuracy)", "",
              _table(abl.pivot(index="ablation", columns="model", values="accuracy").reset_index()), ""]
    if rob is None and abl is None:
        L += ["_Not available - run robustness.py and ablation.py._", ""]

    # ---- 6
    L += ["## 6. Data limitations", "",
          "- Only 3 participants form the test set, so results describe generalisation to new "
          "signers with wide uncertainty; the confidence intervals ignore the grouping by participant.",
          "- The `car` class has only 41 test samples (fewer than the others).",
          "- Hand visibility varies a lot (median 14 original frames with a detected hand); "
          "see the hand-frame analysis above before interpreting errors.",
          "- 62.6% of original sequences have fewer than 30 frames and were resampled (nearest frame).",
          "- Two samples were excluded at extraction (participants 61333 and 30680).",
          "- Results use the participant split of `split.json` and must be reported together with these limits.", "",
          "Raw results and logs: `results/<script>/` and `results/logs/<script>.log`.", ""]

    path = rd / "final_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    log.info("Final report written to %s", path)
    return path


if __name__ == "__main__":
    main()
