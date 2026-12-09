"""Runs the whole evaluation in the right order.

    python run_all.py                     # everything except the slow split comparison
    python run_all.py --with-split-comparison --epochs 40 --seeds 3
    python run_all.py --only evaluate compare_models final_report
"""
import argparse
import importlib
import traceback

from utils_eval import get_logger

log = get_logger("run_all")

STEPS = ["evaluate", "metrics", "confusion_matrix", "benchmark", "compare_models",
         "error_analysis", "robustness", "ablation", "split_comparison", "final_report"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-split-comparison", action="store_true",
                    help="also retrain models on random vs participant split (slow)")
    ap.add_argument("--seeds", default="3")
    ap.add_argument("--epochs", default="40")
    ap.add_argument("--only", nargs="+", choices=STEPS)
    args = ap.parse_args(argv)

    steps = args.only or [s for s in STEPS if s != "split_comparison" or args.with_split_comparison]
    failed = []
    for step in steps:
        log.info("===== %s =====", step)
        try:
            mod = importlib.import_module(step)
            if step == "split_comparison":
                mod.main(["--seeds", args.seeds, "--epochs", args.epochs])
            elif step in ("evaluate", "benchmark", "robustness", "ablation"):
                mod.main([])
            else:
                mod.main()
        except Exception:
            failed.append(step)
            log.error("%s failed:\n%s", step, traceback.format_exc())

            # MODIFIED: Stop the entire evaluation pipeline after any failed step.
            log.error("Evaluation pipeline stopped.")
            raise
    log.info("Finished. Failed steps: %s", failed or "none")


if __name__ == "__main__":
    main()
