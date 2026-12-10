"""Speed / size benchmark of the four models (end to end from a [30,144] window).

    python benchmark.py [--n-single 100] [--repeats 3]

Writes results/benchmark/ : benchmark_results.csv|json, benchmark.png
Latency is measured on this machine's CPU/GPU, so compare models only with each other.
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_loader
import eval_config as ec
from metrics import compute_metrics
from model_zoo import build_predictor, get_predictions
from utils_eval import get_logger, out_dir, save_csv, save_fig, save_json

log = get_logger("benchmark")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-single", type=int, default=100, help="windows for the batch-size-1 test")
    ap.add_argument("--repeats", type=int, default=3, help="repeats for the full-test-set throughput")
    args = ap.parse_args(argv)

    out = out_dir("benchmark")
    data = data_loader.load_splits()
    Xt, yt = data["test"]["X"], data["test"]["y"]
    test_preds = get_predictions(("test",))["test"]

    rows = []
    for name in ec.MODEL_NAMES:
        try:
            t0 = time.perf_counter()
            p = build_predictor(name)
            load_s = time.perf_counter() - t0

        except Exception as e:
            # MODIFIED: Stop benchmark if any model fails to load.
            log.exception("Failed to load %s. Stopping benchmark.", name)
            raise RuntimeError(
                f"Benchmark stopped: failed to load model '{name}': {e}"
            ) from e
        for i in range(min(10, len(Xt))):          # warm-up
            p.predict_all(Xt[i:i + 1])
        lat = []
        for i in range(min(args.n_single, len(Xt))):
            t0 = time.perf_counter()
            p.predict_all(Xt[i:i + 1])
            lat.append((time.perf_counter() - t0) * 1000)
        thr = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            p.predict_all(Xt)
            thr.append(len(Xt) / (time.perf_counter() - t0))
        acc = np.nan
        if name in test_preds:
            acc = compute_metrics(test_preds[name]["y_true"], test_preds[name]["y_pred"])["accuracy"]
        rows.append({"model": name, "test_accuracy": acc,
                     "latency_ms_bs1_median": float(np.median(lat)),
                     "latency_ms_bs1_p95": float(np.percentile(lat, 95)),
                     "throughput_samples_per_s": float(np.mean(thr)),
                     "n_params": p.n_params, "size_mb": p.size_bytes / 1e6,
                     "load_time_s": load_s})
        log.info("%s: %.2f ms/sample (bs=1), %.0f samples/s", name, rows[-1]["latency_ms_bs1_median"],
                 rows[-1]["throughput_samples_per_s"])

    df = pd.DataFrame(rows)
    save_csv(df, out / "benchmark_results.csv")
    save_json(rows, out / "benchmark_results.json")
    if len(df):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        axes[0].bar(df["model"], df["latency_ms_bs1_median"])
        axes[0].set_title("Latency per window, batch=1 (ms)")
        axes[1].bar(df["model"], df["size_mb"])
        axes[1].set_title("Model size on disk (MB)")
        axes[2].scatter(df["latency_ms_bs1_median"], df["test_accuracy"])
        for _, r in df.iterrows():
            axes[2].annotate(r["model"], (r["latency_ms_bs1_median"], r["test_accuracy"]))
        axes[2].set_xlabel("Latency (ms)")
        axes[2].set_ylabel("Test accuracy")
        axes[2].set_title("Accuracy vs latency")
        save_fig(fig, out / "benchmark.png")
    log.info("Benchmark:\n%s", df.round(3).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
