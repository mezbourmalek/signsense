# SignSense evaluation system

Put these files in the project root, next to `config.py`, `load_data.py` and `augment.py`
(none of those three is modified). Install: `pip install -r requirements.txt`.

    python run_all.py                       # everything except the slow split comparison
    python run_all.py --with-split-comparison --epochs 40 --seeds 3
    python run_all.py --only evaluate compare_models final_report

Each script can also be run alone (`python evaluate.py`, `python robustness.py`, ...).
Every script writes into its own folder `results/<script>/` and its own log `results/logs/<script>.log`.

| File | What it does | Output folder |
|---|---|---|
| eval_config.py | paths, model file names, defaults | - |
| data_loader.py | train/validation/test through `load_data.load_split` + hand_frames, sequence_ids | - |
| model_zoo.py | loads LSTM, GRU, 1D-CNN (5-seed ensemble), SVM; caches predictions | results/evaluate/predictions |
| evaluate.py | main evaluation, classification reports | results/evaluate |
| metrics.py | accuracy, precision, recall, F1, ROC-AUC, top-3, MCC, ECE, CI | results/metrics |
| confusion_matrix.py | confusion matrices, most confused pairs | results/confusion_matrix |
| compare_models.py | comparison table, McNemar tests, per-class F1 | results/compare_models |
| benchmark.py | latency, throughput, size, parameters | results/benchmark |
| robustness.py | noise, rotation, scale, shift, speed, hand dropout, frame drop, mirror | results/robustness |
| error_analysis.py | hand-frame quality, participants, calibration, model agreement, hardest samples | results/error_analysis |
| ablation.py | input ablations (+ optional SVM augmentation retrain) | results/ablation |
| split_comparison.py | random split vs participant split (retrains) | results/split_comparison |
| final_report.py | final_report.md: model comparison, results, error analysis, visualisation | results/final_report |
| run_all.py | runs everything in order | - |

## How each model is fed (as confirmed)
- LSTM, GRU: raw `X` (no `/ scale`, no `make_features`).
- 1D-CNN (5-seed ensemble): `X / cnn_ens_scale.npy`.
- SVM: `make_features(X)` -> 872 features. The function is found automatically (any `.py` in the project with `def make_features(`); it may take a whole batch or one window. To force it, edit `SVM_FEATURE_FN` in `eval_config.py`.

## Where files are searched
Models are searched by name under the project folder (then `config.DATA_DIR`). Use `SIGNSENSE_MODELS` for another folder and `SIGNSENSE_ARRAYS` for the folder with `X.npy`. `cnn_model.keras` (old) is never used.
