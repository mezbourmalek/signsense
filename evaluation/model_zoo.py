
"""
Loads the four models behind one interface and caches their predictions.

Every predictor has:
    predict_all(X[N,30,144]) -> (y_pred[N], proba[N,15])
    n_params, size_bytes

Models:
    LSTM    best_lstm.keras
    GRU     best_gru.keras
    1D-CNN  ensemble of B2_seed100..104.keras
            (probabilities are averaged)
    SVM     svm_model.joblib

get_predictions() runs each model once per split and stores the result in
results/evaluate/predictions/, so every other script reuses it.

CNN models are loaded in a separate Python environment because they use
a different Keras version from LSTM and GRU.
"""

import copy
import json
import os
import subprocess
import tempfile
import time

import joblib
import numpy as np

import data_loader
import eval_config as ec
from utils_eval import get_logger, out_dir, safe_name, save_json


log = get_logger("model_zoo")


# -----------------------------------------------------------------------------
# Helpers

def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _as_proba(p):
    p = np.asarray(p, dtype=np.float64)

    if p.ndim != 2:
        raise ValueError(f"Invalid probability shape: {p.shape}")

    if not np.isfinite(p).all():
        raise ValueError("Model returned NaN or infinite predictions.")

    if p.min() < 0 or not np.allclose(
        p.sum(axis=1), 1.0, atol=1e-3
    ):
        p = _softmax(p)  # Model returned logits.

    return p / p.sum(axis=1, keepdims=True)


def load_keras(path):
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(
            str(path), compile=False
        )
    except ImportError:
        import keras
        return keras.models.load_model(
            str(path), compile=False
        )


def fresh_keras_model(path, lr=1e-3):
    """Same architecture as a saved model, new random weights, ready to train."""

    import tensorflow as tf

    old = load_keras(path)
    new = tf.keras.models.clone_model(old)

    # clone_model does not copy weights.
    act = getattr(
        getattr(old.layers[-1], "activation", None),
        "__name__",
        ""
    )

    new.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=(act != "softmax")
        ),
        metrics=["accuracy"]
    )

    return new


# -----------------------------------------------------------------------------
# Keras predictors: LSTM and GRU

class KerasPredictor:
    kind = "keras"

    def __init__(self, name, paths, scale_path=None, input_fn=None):
        """
        input_fn(X, scale) builds the model input.
        None means the raw X is used.
        """

        self.name = name
        self.paths = [str(p) for p in paths]

        self.scale = (
            np.load(scale_path).reshape(-1).astype(np.float32)
            if scale_path else None
        )

        self.input_fn = input_fn

        self.models = [load_keras(p) for p in paths]

        self.n_params = int(
            sum(m.count_params() for m in self.models)
        )

        self.size_bytes = int(
            sum(os.path.getsize(p) for p in paths)
        )

        self.info = {
            "files": [os.path.basename(p) for p in paths]
        }

    def prep(self, X):
        return (
            self.input_fn(X, self.scale)
            if self.input_fn else X
        )

    @staticmethod
    def _run(model, Xp, batch_size=256):
        outs = [
            np.asarray(
                model(Xp[i:i + batch_size], training=False)
            )
            for i in range(0, len(Xp), batch_size)
        ]

        return _as_proba(np.concatenate(outs))

    def predict_proba(self, X):
        Xp = self.prep(X)

        return np.mean(
            [self._run(m, Xp) for m in self.models],
            axis=0
        )

    def predict_all(self, X):
        p = self.predict_proba(X)
        return p.argmax(axis=1), p


# -----------------------------------------------------------------------------
# External CNN predictor
# CNN models run in the dedicated Keras 3 environment.

class ExternalCNNPredictor:
    """Run the CNN B2 ensemble in its dedicated Keras 3 environment."""

    def __init__(self, paths):
        self.paths = [str(p) for p in paths]

        self.n_params = None

        if len(self.paths) != 5:
            raise RuntimeError(
                f"CNN ensemble must contain exactly 5 models; "
                f"found {len(self.paths)}."
            )

        self.size_bytes = int(
            sum(os.path.getsize(p) for p in self.paths)
        )

        self.worker_path = os.path.join(
            os.path.dirname(__file__),
            "cnn_worker.py"
        )

        if not os.path.isfile(self.worker_path):
            raise FileNotFoundError(
                f"CNN worker not found: {self.worker_path}"
            )

        if not ec.CNN_PYTHON.is_file():
            raise FileNotFoundError(
                f"CNN Python interpreter not found: {ec.CNN_PYTHON}"
            )

        self.info = {
            "type": "CNN ensemble (external Keras 3 process)",
            "n_models": 5,
            "files": [
                os.path.basename(p) for p in self.paths
            ]
        }

    def predict_splits(self, inputs):
        """
        Predict all requested splits in one worker process.
        All five CNN models are loaded once by the worker.

        B2 models receive raw input with shape (N, 30, 144).
        No additional preprocessing or scaling is applied here.
        """

        with tempfile.TemporaryDirectory(
            prefix="signsense_cnn_"
        ) as tmp:

            input_paths = {}
            output_paths = {}

            # Save raw inputs for all requested splits.
            for split_name, X in inputs.items():

                prepared = np.asarray(X, dtype=np.float32)

                if prepared.ndim != 3 or prepared.shape[1:] != (30, 144):
                    raise ValueError(
                        f"Invalid raw CNN input for {split_name}: "
                        f"expected (N, 30, 144), got {prepared.shape}"
                    )

                input_path = os.path.join(
                    tmp,
                    f"{split_name}_input.npy"
                )

                output_path = os.path.join(
                    tmp,
                    f"{split_name}_output.npz"
                )

                np.save(
                    input_path,
                    prepared,
                    allow_pickle=False
                )

                input_paths[split_name] = input_path
                output_paths[split_name] = output_path

            metadata_path = os.path.join(
                tmp,
                "metadata.json"
            )

            manifest_path = os.path.join(
                tmp,
                "manifest.json"
            )

            manifest = {
                "models": self.paths,
                "inputs": input_paths,
                "outputs": output_paths,
                "metadata": metadata_path
            }

            with open(
                manifest_path,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(manifest, f, indent=2)

            # Run CNN worker using the dedicated Python environment.
            result = subprocess.run(
                [
                    str(ec.CNN_PYTHON),
                    self.worker_path,
                    manifest_path
                ],
                capture_output=True,
                text=True,
                check=False
            )

            # Stop evaluation if the worker fails.
            if result.returncode != 0:
                raise RuntimeError(
                    "CNN worker failed. Evaluation stopped.\n"
                    f"STDOUT:\n{result.stdout}\n"
                    f"STDERR:\n{result.stderr}"
                )

            if not os.path.isfile(metadata_path):
                raise RuntimeError(
                    "CNN worker did not produce its metadata file."
                )

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as f:
                metadata = json.load(f)

            # Confirm that all five models were loaded.
            if metadata.get("n_models") != 5:
                raise RuntimeError(
                    "CNN worker did not confirm loading all 5 models."
                )

            self.n_params = metadata["n_params"]

            self.info["tensorflow_version"] = (
                metadata["tensorflow_version"]
            )

            predictions = {}

            # Read predictions for each requested split.
            for split_name, output_path in output_paths.items():

                if not os.path.isfile(output_path):
                    raise RuntimeError(
                        f"CNN worker did not produce predictions "
                        f"for {split_name}."
                    )

                with np.load(
                    output_path,
                    allow_pickle=False
                ) as result:

                    y_pred = result["y_pred"]
                    proba = result["proba"]

                expected_count = len(inputs[split_name])

                if (
                    len(y_pred) != expected_count
                    or proba.shape != (
                        expected_count,
                        ec.N_CLASSES
                    )
                ):
                    raise ValueError(
                        f"Invalid CNN predictions for {split_name}: "
                        f"y_pred={y_pred.shape}, "
                        f"proba={proba.shape}"
                    )

                predictions[split_name] = (y_pred, proba)

            return predictions

    def predict_all(self, X):
        """Keep the same prediction interface as other predictors."""

        return self.predict_splits(
            {"single": X}
        )["single"]


# -----------------------------------------------------------------------------
# SVM

def _unwrap(obj):
    """Joblib file may hold a Pipeline, an SVC, or a dict with model + scaler."""

    if isinstance(obj, dict):
        model = next(
            (
                obj[k]
                for k in (
                    "pipeline",
                    "model",
                    "clf",
                    "svm",
                    "estimator"
                )
                if k in obj
            ),
            None
        )

        if model is None:
            model = next(
                v for v in obj.values()
                if hasattr(v, "predict")
            )

        return model, obj.get("scaler")

    return obj, None


def _call_features(fn, X):
    """make_features may take the whole batch or one window at a time."""

    try:
        out = np.asarray(fn(X))

        if out.ndim == 2 and len(out) == len(X):
            return out

    except Exception:
        pass

    return np.stack([
        np.asarray(fn(s)).reshape(-1)
        for s in X
    ])


class SVMPredictor:
    kind = "sklearn"

    def __init__(self, name, path):
        self.name = name

        self.model, self.scaler = _unwrap(
            joblib.load(path)
        )

        self.size_bytes = int(
            os.path.getsize(path)
        )

        self.mode = "make_features"
        self.n_params = self._count_params()

        self.proba_kind = None

        self.info = {
            "file": os.path.basename(str(path)),
            "feature_mode": self.mode
        }

    # -- features

    def _n_features_in(self):
        for obj in (self.scaler, self.model):
            n = getattr(
                obj,
                "n_features_in_",
                None
            )

            if n:
                return int(n)

        return None

    def raw_features(self, X):
        F = _call_features(
            ec.get_svm_feature_fn(),
            X
        )

        n = self._n_features_in()

        if n and F.shape[1] != n:
            raise ValueError(
                f"make_features gives {F.shape[1]} features "
                f"but the SVM expects {n}."
            )

        return F

    def features(self, X):
        F = self.raw_features(X)

        return (
            self.scaler.transform(F)
            if self.scaler is not None
            else F
        )

    def _count_params(self):
        est = (
            self.model.steps[-1][1]
            if hasattr(self.model, "steps")
            else self.model
        )

        sv = getattr(
            est,
            "support_vectors_",
            None
        )

        dc = getattr(
            est,
            "dual_coef_",
            None
        )

        if sv is None:
            return None

        return int(
            sv.size + (
                dc.size if dc is not None else 0
            )
        )

    # -- predict

    def predict_all(self, X):
        F = self.features(X)

        y_pred = np.asarray(
            self.model.predict(F)
        )

        if y_pred.dtype.kind in "US":
            y_pred = np.array([
                ec.CLASS_NAMES.index(w)
                for w in y_pred
            ])

        proba, kind = None, None

        if hasattr(self.model, "predict_proba"):
            try:
                proba = _as_proba(
                    self.model.predict_proba(F)
                )

                kind = "probability"

            except Exception:
                proba = None

        if (
            proba is None
            and hasattr(self.model, "decision_function")
        ):
            d = np.asarray(
                self.model.decision_function(F)
            )

            if d.ndim == 2 and d.shape[1] == ec.N_CLASSES:
                proba = _softmax(d)
                kind = "softmax(decision_function)"

        if proba is None:
            proba = np.eye(ec.N_CLASSES)[
                y_pred.astype(int)
            ]

            kind = "one-hot"

        self.proba_kind = kind
        self.info["proba_kind"] = kind

        return y_pred.astype(int), proba

    def refit(self, X_train, y_train):
        """
        New predictor with the same settings fitted on other data
        (ablation / split comparison).
        """

        from sklearn.base import clone

        new = copy.copy(self)
        new.model = clone(self.model)

        F = self.raw_features(X_train)

        if self.scaler is not None:
            new.scaler = clone(self.scaler)
            F = new.scaler.fit_transform(F)

        new.model.fit(F, y_train)

        return new


# -----------------------------------------------------------------------------
# Factory

def build_predictor(name):

    if name == "LSTM":
        return KerasPredictor(
            name,
            [ec.find_file(ec.LSTM_FILE)]
        )  # Raw X: (N, 30, 144)

    if name == "GRU":
        return KerasPredictor(
            name,
            [ec.find_file(ec.GRU_FILE)]
        )  # Raw X: (N, 30, 144)

    if name == "1D-CNN":

        paths = [
            ec.find_cnn_file(f)
            for f in ec.CNN_ENSEMBLE_FILES
        ]

        # Require all five CNN ensemble members.
        # Never run a partial ensemble.
        if len(paths) != len(ec.CNN_ENSEMBLE_FILES):

            found = {
                os.path.basename(p)
                for p in paths
            }

            missing = [
                f for f in ec.CNN_ENSEMBLE_FILES
                if f not in found
            ]

            raise FileNotFoundError(
                f"1D-CNN ensemble is incomplete: "
                f"found {len(paths)}/"
                f"{len(ec.CNN_ENSEMBLE_FILES)} models. "
                f"Missing: {missing}"
            )

        # CNN models are loaded in the dedicated Keras 3 environment.
        return ExternalCNNPredictor(paths)

    if name == "SVM":
        return SVMPredictor(
            name,
            ec.find_file(ec.SVM_FILE)
        )

    raise ValueError(
        f"Unknown model '{name}'"
    )


def build_predictors(names=None, val=None):
    """Load all requested models; stop immediately if any model fails to load."""

    preds = {}

    for name in names or ec.MODEL_NAMES:

        try:
            preds[name] = build_predictor(name)

        except Exception as e:

            # Do not skip failed models.
            # A partial model comparison is invalid.
            log.exception(
                "Could not load %s; stopping evaluation.",
                name
            )

            raise RuntimeError(
                f"Evaluation stopped: failed to load model "
                f"'{name}': {e}"
            ) from e

    return preds


# -----------------------------------------------------------------------------
# Cached predictions

def _cache_path(name, split):
    d = out_dir("evaluate") / "predictions"

    d.mkdir(
        parents=True,
        exist_ok=True
    )

    return d / f"{safe_name(name)}_{split}.npz"


def get_predictions(
    splits=("validation", "test"),
    names=None,
    refresh=False
):
    """
    Returns:
        {
            split: {
                model: dict(
                    y_true,
                    y_pred,
                    proba,
                    groups,
                    hand_frames,
                    sequence_ids
                )
            }
        }
    """

    names = list(
        names or ec.MODEL_NAMES
    )

    todo = [
        n for n in names
        if refresh or any(
            not _cache_path(n, s).exists()
            for s in splits
        )
    ]

    if todo:

        data = data_loader.load_splits()

        info_path = (
            out_dir("evaluate") / "model_info.json"
        )

        info = {}

        predictors = build_predictors(
            todo,
            val=data["validation"]
        )

        for name, p in predictors.items():

            t0 = time.perf_counter()

            # CNN: process all requested splits in one worker call.
            # The five CNN models are loaded only once.
            if isinstance(p, ExternalCNNPredictor):

                predictions = p.predict_splits({
                    s: data[s]["X"]
                    for s in splits
                })

            else:

                predictions = {
                    s: p.predict_all(data[s]["X"])
                    for s in splits
                }

            # Save predictions and log accuracy for each split.
            for s in splits:

                d = data[s]

                y_pred, proba = predictions[s]

                log.info(
                    "%s on %s: acc=%.4f",
                    name,
                    s,
                    float(
                        (y_pred == d["y"]).mean()
                    )
                )

                np.savez_compressed(
                    _cache_path(name, s),
                    y_true=d["y"],
                    y_pred=y_pred,
                    proba=proba.astype(np.float32),
                    groups=d["groups"],
                    hand_frames=d["hand_frames"],
                    sequence_ids=d["sequence_ids"]
                )

            log.info(
                "%s: all requested splits completed in %.1fs",
                name,
                time.perf_counter() - t0
            )

            info[name] = {
                **p.info,
                "n_params": p.n_params,
                "size_bytes": p.size_bytes
            }

        old = {}

        if info_path.exists():
            old = json.loads(
                info_path.read_text(
                    encoding="utf-8"
                )
            )

        old.update(info)

        save_json(
            old,
            info_path
        )

    # Load cached predictions.
    out = {
        s: {}
        for s in splits
    }

    for s in splits:

        for n in names:

            path = _cache_path(n, s)

            if path.exists():

                with np.load(
                    path,
                    allow_pickle=False
                ) as cached:

                    out[s][n] = {
                        k: v
                        for k, v in cached.items()
                    }

    return out
