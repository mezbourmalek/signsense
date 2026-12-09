"""Evaluation settings for SignSense.

Extends config.py (never edits it). Everything the evaluation scripts need to
know about file locations, model files and defaults lives here.

Environment variables (all optional):
    SIGNSENSE_ARRAYS   folder that contains X.npy, y.npy, groups.npy, ...
    SIGNSENSE_MODELS   extra folder(s) to search for model files (os.pathsep separated)
    SIGNSENSE_RESULTS  where evaluation results are written (default: <project>/eval_results)
"""

import logging
import os
import re
from pathlib import Path

import config


PROJECT_DIR = Path(__file__).resolve().parent

# All evaluation outputs are stored here by default.
RESULTS_DIR = Path(
    os.environ.get("SIGNSENSE_RESULTS", PROJECT_DIR / "eval_results")
)

CLASS_NAMES = list(config.WORDS)
N_CLASSES = len(CLASS_NAMES)
SEQ_LEN = config.SEQUENCE_LENGTH
N_FEATURES = config.FEATURES_PER_FRAME
SEED = 42


# ---------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------

MODEL_NAMES = ["LSTM", "GRU", "1D-CNN", "SVM"]

LSTM_FILE = "best_lstm.keras"
GRU_FILE = "best_gru.keras"

# New B2 CNN ensemble: five models, raw input (30, 144).
CNN_ENSEMBLE_FILES = [
    f"B2_seed{seed}.keras"
    for seed in range(100, 105)
]

# Exact folder containing the five B2 models.
CNN_MODELS_DIR = PROJECT_DIR.parent / "Model results" / "1D-CNN"

SVM_FILE = "svm_model.joblib"


# Python interpreter dedicated to loading CNN models (Keras 3).
CNN_PYTHON = Path(
    r"C:\Users\Dell\anaconda3\envs\cnn_eval\python.exe"
)


# CNN receives raw input (N, 30, 144).
# No scaling, cnn_prep, or additional preprocessing.
# LSTM and GRU also receive raw X.
# SVM uses make_features(X) -> (N, 872).


# ---------------------------------------------------------------------
# SVM feature function
# ---------------------------------------------------------------------

SVM_FEATURE_FN = None


# ---------------------------------------------------------------------
# File searching
# ---------------------------------------------------------------------

_SKIP_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".idea",
    "node_modules",
    "results",
    "eval_results",
    "raw",
    ".ipynb_checkpoints",
}

_FILE_CACHE = {}
_log = logging.getLogger("eval_config")


def _search_roots():
    extra = [
        Path(p)
        for p in os.environ.get("SIGNSENSE_MODELS", "").split(os.pathsep)
        if p
    ]

    return extra + [PROJECT_DIR, PROJECT_DIR.parent, Path(config.DATA_DIR),]


def find_file(name, required=True):
    """Find a file by name under the project, then the data directory."""

    if name in _FILE_CACHE:
        return _FILE_CACHE[name]

    hits = []

    for root in _search_roots():
        if not root.exists():
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if d not in _SKIP_DIRS
            ]

            if name in filenames:
                hits.append(Path(dirpath) / name)

        if hits:
            break

    if not hits:
        if required:
            raise FileNotFoundError(
                f"Could not find '{name}' under "
                f"{[str(r) for r in _search_roots()]}. "
                "Set SIGNSENSE_MODELS to the folder that contains it."
            )

        _FILE_CACHE[name] = None
        return None

    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    if len(hits) > 1:
        _log.warning(
            "Several copies of %s found, using the newest: %s",
            name,
            hits[0],
        )

    _FILE_CACHE[name] = hits[0]
    return hits[0]


def find_cnn_file(name):
    """Find a B2 CNN model in the dedicated CNN models directory."""

    path = CNN_MODELS_DIR / name

    if not path.is_file():
        raise FileNotFoundError(
            f"CNN model not found: {path}"
        )

    return path


# ---------------------------------------------------------------------
# SVM feature function discovery
# ---------------------------------------------------------------------

def get_svm_feature_fn():
    """Return the project's make_features function."""

    if SVM_FEATURE_FN is not None:
        return SVM_FEATURE_FN

    if "make_features" in _FILE_CACHE:
        return _FILE_CACHE["make_features"]

    import importlib.util
    import sys

    for root in (PROJECT_DIR, Path(config.DATA_DIR)):
        if not root.exists():
            continue

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames if d not in _SKIP_DIRS
            ]

            for fn in filenames:
                if not fn.endswith(".py") or fn in (
                    "eval_config.py",
                    "model_zoo.py",
                ):
                    continue

                path = Path(dirpath) / fn

                try:
                    if not re.search(
                        r"(?m)^def make_features\(",
                        path.read_text(
                            encoding="utf-8",
                            errors="ignore",
                        ),
                    ):
                        continue
                except OSError:
                    continue

                if str(PROJECT_DIR) not in sys.path:
                    sys.path.insert(0, str(PROJECT_DIR))

                spec = importlib.util.spec_from_file_location(
                    path.stem,
                    path,
                )

                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)

                _FILE_CACHE["make_features"] = mod.make_features

                _log.warning(
                    "make_features found in %s",
                    path,
                )

                return mod.make_features

    # If not in a .py file, extract it from a notebook.
    try:
        from utils_eval import make_features_from_notebooks

        fn = make_features_from_notebooks(PROJECT_DIR.parent)

        if fn is not None:
            _FILE_CACHE["make_features"] = fn
            return fn

    except Exception as e:
        raise RuntimeError(
            f"make_features was found in a notebook but could not "
            f"be extracted ({e}). Run "
            "python utils_eval.py extract-features "
            "to write svm_features.py and fix it there."
        ) from e

    raise FileNotFoundError(
        "make_features() not found in any .py file or notebook "
        "of the project. Write in eval_config.py: "
        "from <your_module> import make_features ; "
        "SVM_FEATURE_FN = make_features"
    )


# ---------------------------------------------------------------------
# Dataset arrays directory
# ---------------------------------------------------------------------

def get_arrays_dir():

    env = os.environ.get("SIGNSENSE_ARRAYS")

    cands = [Path(env)] if env else []

    cands += [
        PROJECT_DIR / "arrays",
        Path(config.PROCESSED_DIR) / "arrays",
        Path(config.PROCESSED_DIR),
        Path(config.DATA_DIR) / "arrays",
    ]

    for c in cands:
        if (c / "X.npy").exists():
            return c

    raise FileNotFoundError(
        "X.npy not found. Set the SIGNSENSE_ARRAYS environment "
        "variable to the folder that contains X.npy. "
        f"Looked in: {[str(c) for c in cands]}"
    )
