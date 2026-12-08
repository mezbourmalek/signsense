# SignSense evaluation system

The evaluation files are located in the `evaluation/` directory, inside the project root, next to the project's `config.py`, `load_data.py` and `augment.py` (none of those three is modified). Install: `pip install -r requirements.txt`.

Run the commands from the project root:

```bash
python evaluation/run_all.py                       # everything except the slow split comparison
python evaluation/run_all.py --with-split-comparison --epochs 40 --seeds 3
python evaluation/run_all.py --only evaluate compare_models final_report
```

Each script can also be run alone (`python evaluation/evaluate.py`, `python evaluation/robustness.py`, ...).

Every script writes into its own folder `evaluation/eval_results/<script>/` and its own log `evaluation/eval_results/logs/<script>.log`.

| File | What it does | Output folder |
|---|---|---|
| eval_config.py | paths, model file names, defaults | - |
| data_loader.py | train/validation/test through `load_data.load_split` + hand_frames, sequence_ids | - |
| model_zoo.py | loads LSTM, GRU, 1D-CNN (B2 5-model ensemble), SVM; caches predictions | eval_results/evaluate/predictions |
| cnn_worker.py | loads the five B2 CNN models in the dedicated CNN environment and generates ensemble predictions | temporary files |
| evaluate.py | main evaluation, classification reports | eval_results/evaluate |
| metrics.py | accuracy, precision, recall, F1, ROC-AUC, top-3, MCC, ECE, CI | eval_results/metrics |
| confusion_matrix.py | confusion matrices, most confused pairs | eval_results/confusion_matrix |
| compare_models.py | comparison table, McNemar tests, per-class F1 | eval_results/compare_models |
| benchmark.py | latency, throughput, size, parameters | eval_results/benchmark |
| robustness.py | noise, rotation, scale, shift, speed, hand dropout, frame drop, mirror | eval_results/robustness |
| error_analysis.py | hand-frame quality, participants, calibration, model agreement, hardest samples | eval_results/error_analysis |
| ablation.py | input ablations (+ optional SVM augmentation retrain) | eval_results/ablation |
| split_comparison.py | random split vs participant split (retrains) | eval_results/split_comparison |
| final_report.py | final_report.md: model comparison, results, error analysis, visualisation | eval_results/final_report |
| run_all.py | runs everything in order | - |

## How each model is fed (as confirmed)

- LSTM, GRU: raw `X` (no scaling, no `make_features`).
- 1D-CNN (B2 5-model ensemble): raw `X` with shape `(N, 30, 144)`.The five models' probabilities are averaged to produce the ensemble prediction.
- SVM: `make_features(X)` -> 872 features. The function is found automatically (any `.py` in the project with `def make_features(`); it may take a whole batch or one window. To force it, edit `SVM_FEATURE_FN` in `eval_config.py`.

## Where files are searched

Models are searched by name under the project folder (then `config.DATA_DIR`). Use `SIGNSENSE_MODELS` for another folder and `SIGNSENSE_ARRAYS` for the folder with `X.npy`. The five B2 CNN model files are searched in the dedicated `Model results/1D-CNN` directory configured in `eval_config.py`. The old CNN model and its scaling file are not used.