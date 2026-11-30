"""Loads the four models behind one interface and caches their predictions.

Every predictor has:
    predict_all(X[N,30,144]) -> (y_pred[N], proba[N,15])
    n_params, size_bytes

Models:
    LSTM    lstm.keras
    GRU     gru.keras
    1D-CNN  ensemble of cnn_ens_seed0..4.keras (probabilities are averaged)
    SVM     svm_model.joblib

get_predictions() runs each model once per split and stores the result in
results/evaluate/predictions/, so every other script reuses it.
"""
import copy
import json
import os
import time

import joblib
import numpy as np

import data_loader
import eval_config as ec
from utils_eval import cnn_prep, get_logger, out_dir, safe_name, save_json

log = get_logger("model_zoo")


# ----------------------------------------------------------------------------- helpers
def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _as_proba(p):
    p = np.asarray(p, dtype=np.float64)
    if p.min() < 0 or not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):
        p = _softmax(p)  # model returned logits
    return p / p.sum(axis=1, keepdims=True)


def load_keras(path):
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(str(path), compile=False)
    except ImportError:
        import keras
        return keras.models.load_model(str(path), compile=False)


def fresh_keras_model(path, lr=1e-3):
    """Same architecture as a saved model, new random weights, ready to train."""
    import tensorflow as tf
    old = load_keras(path)
    new = tf.keras.models.clone_model(old)  # clone_model does not copy weights
    act = getattr(getattr(old.layers[-1], "activation", None), "__name__", "")
    new.compile(optimizer=tf.keras.optimizers.Adam(lr),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=(act != "softmax")),
                metrics=["accuracy"])
    return new


# ----------------------------------------------------------------------------- Keras
class KerasPredictor:
    kind = "keras"

    def __init__(self, name, paths, scale_path=None, input_fn=None):
        """input_fn(X, scale) builds the model input; None = the raw X."""
        self.name = name
        self.paths = [str(p) for p in paths]
        self.scale = np.load(scale_path).reshape(-1).astype(np.float32) if scale_path else None
        self.input_fn = input_fn
        self.models = [load_keras(p) for p in paths]
        self.n_params = int(sum(m.count_params() for m in self.models))
        self.size_bytes = int(sum(os.path.getsize(p) for p in paths))
        self.info = {"files": [os.path.basename(p) for p in paths]}

    def prep(self, X):
        return self.input_fn(X, self.scale) if self.input_fn else X

    @staticmethod
    def _run(model, Xp, batch_size=256):
        outs = [np.asarray(model(Xp[i:i + batch_size], training=False))
                for i in range(0, len(Xp), batch_size)]
        return _as_proba(np.concatenate(outs))

    def predict_proba(self, X):
        Xp = self.prep(X)
        return np.mean([self._run(m, Xp) for m in self.models], axis=0)

    def predict_all(self, X):
        p = self.predict_proba(X)
        return p.argmax(axis=1), p


# ----------------------------------------------------------------------------- SVM
def _unwrap(obj):
    """joblib file may hold a Pipeline, an SVC, or a dict with model + scaler."""
    if isinstance(obj, dict):
        model = next((obj[k] for k in ("pipeline", "model", "clf", "svm", "estimator")
                      if k in obj), None)
        if model is None:
            model = next(v for v in obj.values() if hasattr(v, "predict"))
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
    return np.stack([np.asarray(fn(s)).reshape(-1) for s in X])


class SVMPredictor:
    kind = "sklearn"

    def __init__(self, name, path):
        self.name = name
        self.model, self.scaler = _unwrap(joblib.load(path))
        self.size_bytes = int(os.path.getsize(path))
        self.mode = "make_features"
        self.n_params = self._count_params()
        self.proba_kind = None
        self.info = {"file": os.path.basename(str(path)), "feature_mode": self.mode}

    # -- features
    def _n_features_in(self):
        for obj in (self.scaler, self.model):
            n = getattr(obj, "n_features_in_", None)
            if n:
                return int(n)
        return None

    def raw_features(self, X):
        F = _call_features(ec.get_svm_feature_fn(), X)
        n = self._n_features_in()
        if n and F.shape[1] != n:
            raise ValueError(f"make_features gives {F.shape[1]} features but the SVM expects {n}.")
        return F

    def features(self, X):
        F = self.raw_features(X)
        return self.scaler.transform(F) if self.scaler is not None else F

    def _count_params(self):
        est = self.model.steps[-1][1] if hasattr(self.model, "steps") else self.model
        sv = getattr(est, "support_vectors_", None)
        dc = getattr(est, "dual_coef_", None)
        if sv is None:
            return None
        return int(sv.size + (dc.size if dc is not None else 0))

    # -- predict
    def predict_all(self, X):
        F = self.features(X)
        y_pred = np.asarray(self.model.predict(F))
        if y_pred.dtype.kind in "US":
            y_pred = np.array([ec.CLASS_NAMES.index(w) for w in y_pred])
        proba, kind = None, None
        if hasattr(self.model, "predict_proba"):
            try:
                proba, kind = _as_proba(self.model.predict_proba(F)), "probability"
            except Exception:
                proba = None
        if proba is None and hasattr(self.model, "decision_function"):
            d = np.asarray(self.model.decision_function(F))
            if d.ndim == 2 and d.shape[1] == ec.N_CLASSES:
                proba, kind = _softmax(d), "softmax(decision_function)"
        if proba is None:
            proba, kind = np.eye(ec.N_CLASSES)[y_pred.astype(int)], "one-hot"
        self.proba_kind = kind
        self.info["proba_kind"] = kind
        return y_pred.astype(int), proba

    def refit(self, X_train, y_train):
        """New predictor with the same settings fitted on other data (ablation / split comparison)."""
        from sklearn.base import clone
        new = copy.copy(self)
        new.model = clone(self.model)
        F = self.raw_features(X_train)
        if self.scaler is not None:
            new.scaler = clone(self.scaler)
            F = new.scaler.fit_transform(F)
        new.model.fit(F, y_train)
        return new


# ----------------------------------------------------------------------------- factory
def build_predictor(name):
    if name == "LSTM":
        return KerasPredictor(name, [ec.find_file(ec.LSTM_FILE)])  # raw X
    if name == "GRU":
        return KerasPredictor(name, [ec.find_file(ec.GRU_FILE)])  # raw X
    if name == "1D-CNN":
        paths = [p for p in (ec.find_file(f, required=False) for f in ec.CNN_ENSEMBLE_FILES) if p]

        # MODIFIED: Require all five CNN ensemble members; never run a partial ensemble.
        if len(paths) != len(ec.CNN_ENSEMBLE_FILES):
            found = {os.path.basename(p) for p in paths}
            missing = [f for f in ec.CNN_ENSEMBLE_FILES if f not in found]
            raise FileNotFoundError(
                f"1D-CNN ensemble is incomplete: found {len(paths)}/"
                f"{len(ec.CNN_ENSEMBLE_FILES)} models. Missing: {missing}"
            )

        # MODIFIED: KerasPredictor loads every member; any load failure propagates
        # and prevents the evaluation from continuing with an incomplete ensemble.
        return KerasPredictor(name, paths, ec.find_file(ec.CNN_ENSEMBLE_SCALE),
                              input_fn=cnn_prep)  # 290 channels: X/scale, differences, hand flags
    if name == "SVM":
        return SVMPredictor(name, ec.find_file(ec.SVM_FILE))
    raise ValueError(f"Unknown model '{name}'")


def build_predictors(names=None, val=None):
    """Load all requested models; stop immediately if any model fails to load."""
    preds = {}
    for name in names or ec.MODEL_NAMES:
        try:
            preds[name] = build_predictor(name)
        except Exception as e:
            # MODIFIED: Do not skip failed models. A partial model comparison is invalid.
            log.exception("Could not load %s; stopping evaluation.", name)
            raise RuntimeError(
                f"Evaluation stopped: failed to load model '{name}': {e}"
            ) from e
    return preds


# ----------------------------------------------------------------------------- cached predictions
def _cache_path(name, split):
    d = out_dir("evaluate") / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{safe_name(name)}_{split}.npz"


def get_predictions(splits=("validation", "test"), names=None, refresh=False):
    """{split: {model: dict(y_true, y_pred, proba, groups, hand_frames, sequence_ids)}}"""
    names = list(names or ec.MODEL_NAMES)
    todo = [n for n in names
            if refresh or any(not _cache_path(n, s).exists() for s in splits)]
    if todo:
        data = data_loader.load_splits()
        info_path = out_dir("evaluate") / "model_info.json"
        info = {}
        for name, p in build_predictors(todo, val=data["validation"]).items():
            for s in splits:
                d = data[s]
                t0 = time.perf_counter()
                y_pred, proba = p.predict_all(d["X"])
                log.info("%s on %s: acc=%.4f (%.1fs)", name, s,
                         float((y_pred == d["y"]).mean()), time.perf_counter() - t0)
                np.savez_compressed(_cache_path(name, s), y_true=d["y"], y_pred=y_pred,
                                    proba=proba.astype(np.float32), groups=d["groups"],
                                    hand_frames=d["hand_frames"], sequence_ids=d["sequence_ids"])
            info[name] = {**p.info, "n_params": p.n_params, "size_bytes": p.size_bytes}
        old = {}
        if info_path.exists():
            old = json.loads(info_path.read_text(encoding="utf-8"))
        old.update(info)
        save_json(old, info_path)

    out = {s: {} for s in splits}
    for s in splits:
        for n in names:
            path = _cache_path(n, s)
            if path.exists():
                out[s][n] = {k: v for k, v in np.load(path).items()}
    return out