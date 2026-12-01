# SignSense - Final Evaluation Report

Generated: 2026-12-01  
Models: LSTM, GRU, 1D-CNN (5-seed ensemble), SVM  
Split: participant-based (15 train / 3 validation / 3 test participants, `splits/split.json`)

## 1. Model Comparison

Test set, sorted by macro F1. CI = 95% bootstrap over samples.

| rank | model | test_accuracy | acc_ci95 | precision_macro | recall_macro | f1_macro | roc_auc | top3_acc | mcc | val_accuracy | val_minus_test | latency_ms_per_sample | params | size_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1D-CNN | 0.9042 | 0.883-0.925 | 0.9064 | 0.9048 | 0.9036 | 0.9943 | 0.9767 | 0.8976 | 0.7337 | -0.1705 | 6772.6703 | 3136715 | 38.1399 |
| 2 | GRU | 0.8796 | 0.857-0.903 | 0.8781 | 0.8802 | 0.8778 | 0.9921 | 0.9656 | 0.8712 | 0.6784 | -0.2012 | 57.2518 | 213519 | 2.6027 |
| 3 | LSTM | 0.8673 | 0.844-0.891 | 0.8679 | 0.8690 | 0.8650 | 0.9911 | 0.9668 | 0.8583 | 0.6834 | -0.1839 | 48.8817 | 91663 | 1.1404 |
| 4 | SVM | 0.8022 | 0.775-0.829 | 0.8062 | 0.8036 | 0.8027 | 0.9651 | 0.9435 | 0.7884 | 0.6533 | -0.1489 | 5.4009 | 452766 | 4.5195 |

**Best by macro F1:** 1D-CNN (accuracy 0.9042, macro F1 0.9036).

**Paired comparison (exact McNemar, same test samples):**

- LSTM vs GRU: p = 0.2529 (not significant at 0.05)
- LSTM vs 1D-CNN: p = 0.0004 (significant at 0.05)
- LSTM vs SVM: p = 0.0000 (significant at 0.05)
- GRU vs 1D-CNN: p = 0.0225 (significant at 0.05)
- GRU vs SVM: p = 0.0000 (significant at 0.05)
- 1D-CNN vs SVM: p = 0.0000 (significant at 0.05)

5 of 6 pairs differ significantly. Only 3 test participants were used, so treat small differences with care.

**Speed and size:**

| model | test_accuracy | latency_ms_bs1_median | latency_ms_bs1_p95 | throughput_samples_per_s | n_params | size_mb | load_time_s |
|---|---|---|---|---|---|---|---|
| LSTM | 0.8673 | 48.8817 | 59.4772 | 2596.3970 | 91663 | 1.1404 | 5.9990 |
| GRU | 0.8796 | 57.2518 | 68.8702 | 1808.8439 | 213519 | 2.6027 | 0.3460 |
| 1D-CNN | 0.9042 | 6772.6703 | 9776.7913 | 100.0342 | 3136715 | 38.1399 | 0.0054 |
| SVM | 0.8022 | 5.4009 | 7.1838 | 1098.0964 | 452766 | 4.5195 | 0.0926 |

![Test accuracy and macro F1](../compare_models/model_comparison.png)

*Test accuracy and macro F1*

## 2. Results

### Validation and test metrics

| model | split | accuracy | precision_macro | recall_macro | f1_macro | roc_auc_ovr_macro | top3_accuracy | mcc | ece |
|---|---|---|---|---|---|---|---|---|---|
| LSTM | validation | 0.6834 | 0.7109 | 0.6811 | 0.6797 | 0.9361 | 0.8141 | 0.6630 | 0.1551 |
| GRU | validation | 0.6784 | 0.7055 | 0.6751 | 0.6761 | 0.9358 | 0.7990 | 0.6576 | 0.1590 |
| 1D-CNN | validation | 0.7337 | 0.7442 | 0.7329 | 0.7269 | 0.9653 | 0.8593 | 0.7161 | 0.1355 |
| SVM | validation | 0.6533 | 0.6775 | 0.6508 | 0.6489 | 0.8914 | 0.7839 | 0.6305 | 0.1177 |
| LSTM | test | 0.8673 | 0.8679 | 0.8690 | 0.8650 | 0.9911 | 0.9668 | 0.8583 | 0.0480 |
| GRU | test | 0.8796 | 0.8781 | 0.8802 | 0.8778 | 0.9921 | 0.9656 | 0.8712 | 0.0440 |
| 1D-CNN | test | 0.9042 | 0.9064 | 0.9048 | 0.9036 | 0.9943 | 0.9767 | 0.8976 | 0.0535 |
| SVM | test | 0.8022 | 0.8062 | 0.8036 | 0.8027 | 0.9651 | 0.9435 | 0.7884 | 0.1714 |

### Random split vs participant split

_Not available - run split_comparison.py._

Per-class reports: `results/evaluate/classification_report_<model>_<split>.txt`; per-class tables: `results/metrics/`.

## 3. Error Analysis

### Accuracy vs frames with a detected hand

| hand_frames_bin | 1D-CNN | GRU | LSTM | SVM |
|---|---|---|---|---|
| 10-19 | 0.9494 | 0.9326 | 0.9045 | 0.8652 |
| 5-9 | 0.8387 | 0.7984 | 0.7984 | 0.7097 |
| <5 | 0.6881 | 0.6697 | 0.6606 | 0.5046 |
| >=20 | 0.9628 | 0.9380 | 0.9280 | 0.8834 |

### Confidence of correct vs wrong predictions

| model | mean_conf_correct | mean_conf_wrong | ece | spearman_handframes_vs_correct | spearman_p |
|---|---|---|---|---|---|
| LSTM | 0.9559 | 0.6496 | 0.0480 | 0.2386 | 0.0000 |
| GRU | 0.9559 | 0.6711 | 0.0440 | 0.2473 | 0.0000 |
| 1D-CNN | 0.9783 | 0.7472 | 0.0535 | 0.2650 | 0.0000 |
| SVM | 0.6565 | 0.6146 | 0.1714 | 0.2712 | 0.0000 |

### Agreement between models

| measure | share_of_test_samples |
|---|---|
| all_models_correct | 0.7334 |
| all_models_wrong | 0.0491 |
| at_least_one_correct (oracle) | 0.9509 |
| majority_vote_accuracy | 0.8968 |
| only_LSTM_correct | 0.0037 |
| only_GRU_correct | 0.0061 |
| only_1D-CNN_correct | 0.0147 |
| only_SVM_correct | 0.0111 |

**40 test samples are misclassified by every model** (see `results/error_analysis/hardest_samples.csv`).

Most confused word pairs per model: `results/error_analysis/top_confusions_<model>.csv`.

![Accuracy by hand-frame count, per participant, reliability diagram](../error_analysis/error_analysis.png)

*Accuracy by hand-frame count, per participant, reliability diagram*

## 4. Visualisation

![Confusion matrices, test set](../confusion_matrix/cm_all_models_test.png)

*Confusion matrices, test set*

![Per-class F1, test set](../compare_models/per_class_f1_heatmap.png)

*Per-class F1, test set*

![Latency, size and accuracy vs latency](../benchmark/benchmark.png)

*Latency, size and accuracy vs latency*

![Accuracy under perturbations](../robustness/robustness_curves.png)

*Accuracy under perturbations*

![Accuracy drop per input ablation](../ablation/ablation_drop.png)

*Accuracy drop per input ablation*

## 5. Robustness and Ablation

### Robustness (mean over all perturbations)

| model | mean_accuracy | mean_retention | worst_accuracy | worst_perturbation | worst_level |
|---|---|---|---|---|---|
| 1D-CNN | 0.8979 | 0.9931 | 0.8391 | speed | 0.6000 |
| LSTM | 0.8556 | 0.9865 | 0.7916 | shift | 0.3000 |
| GRU | 0.8597 | 0.9773 | 0.7850 | rotation | 30.0000 |
| SVM | 0.7304 | 0.9104 | 0.0807 | rotation | 30.0000 |

### Ablation (accuracy)

| ablation | 1D-CNN | GRU | LSTM | SVM |
|---|---|---|---|---|
| first_half_only | 0.8120 | 0.7776 | 0.7887 | 0.7162 |
| full_input | 0.9042 | 0.8796 | 0.8673 | 0.8022 |
| middle_half_only | 0.8194 | 0.8059 | 0.8034 | 0.7666 |
| no_hands | 0.0995 | 0.0860 | 0.0983 | 0.0835 |
| no_left_hand | 0.6769 | 0.6462 | 0.6425 | 0.5786 |
| no_pose | 0.2285 | 0.7764 | 0.7015 | 0.0504 |
| no_right_hand | 0.3268 | 0.3182 | 0.3243 | 0.3059 |
| no_z | 0.8993 | 0.8378 | 0.8010 | 0.6314 |
| second_half_only | 0.7912 | 0.7998 | 0.7703 | 0.7322 |
| shuffled_frames | 0.8493 | 0.7797 | 0.7952 | 0.7174 |

## 6. Data limitations

- Only 3 participants form the test set, so results describe generalisation to new signers with wide uncertainty; the confidence intervals ignore the grouping by participant.
- The `car` class has only 41 test samples (fewer than the others).
- Hand visibility varies a lot (median 14 original frames with a detected hand); see the hand-frame analysis above before interpreting errors.
- 62.6% of original sequences have fewer than 30 frames and were resampled (nearest frame).
- Two samples were excluded at extraction (participants 61333 and 30680).
- Results use the participant split of `split.json` and must be reported together with these limits.

Raw results and logs: `results/<script>/` and `results/logs/<script>.log`.
