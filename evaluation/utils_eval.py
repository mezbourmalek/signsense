"""Shared helpers used by all scripts.

1. Results: out_dir, get_logger, save_json/csv/fig, df_to_markdown, set_seed.
2. 1D-CNN (from your training notebook): cnn_prep (the 290-channel input), train_cnn_one
   (your recipe, used by split_comparison.py to retrain the CNN).
3. make_features for the SVM: found automatically inside your notebook (.ipynb) when it is
   not in a .py file. To inspect what was extracted:
       python utils_eval.py extract-features [notebook.ipynb]
   (writes svm_features.py and tests it; if that file exists it is used instead).
"""
import ast
import json
import logging
import random
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import eval_config as ec  # noqa: E402


def out_dir(name):
    """results/<name>/ - every script writes into its own folder."""
    d = ec.RESULTS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logger(name):
    """Console + results/logs/<name>.log (one log file per script)."""
    logger = logging.getLogger(f"signsense.{name}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    log_dir = ec.RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / f"{name}.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_Encoder)


def save_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8")


def df_to_markdown(df, floatfmt="{:.4f}"):
    """Small markdown table writer (no extra dependency)."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return "n/a"
            return str(int(v)) if float(v).is_integer() and abs(v) >= 100 else floatfmt.format(v)
        return str(v).replace("|", "/")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.values) + " |")
    return "\n".join(lines)


def save_fig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def safe_name(name):
    return name.replace(" ", "_").replace("/", "_")


# =============================================================================
# 1D-CNN: input pipeline and training recipe (copied from your notebook)
# =============================================================================
CNN_BEST_CFG = dict(filters=96, kernel=5, spatial=0.2, drop=0.3, l2=1e-4, dense=64,
                    smooth=0.0, lr=5e-4, batch=64, copies=3, aug=1.5)
CNN_EPOCHS = 60


def cnn_prep(X, s):
    """X / s -> [X, masked frame differences, left-hand flag, right-hand flag] = 290 channels."""
    X = np.asarray(X).astype(np.float32) / np.asarray(s, dtype=np.float32)
    mL = (np.abs(X[:, :, :63]).sum(2) > 0).astype(np.float32)
    mR = (np.abs(X[:, :, 63:126]).sum(2) > 0).astype(np.float32)
    m = np.concatenate([np.repeat(mL[..., None], 63, 2),
                        np.repeat(mR[..., None], 63, 2),
                        np.ones((*X.shape[:2], 18), np.float32)], 2)
    d = np.zeros_like(X)
    d[:, 1:] = (X[:, 1:] - X[:, :-1]) * m[:, 1:] * m[:, :-1]
    return np.concatenate([X, d, mL[..., None], mR[..., None]], 2)


def _set_aug(strength):
    import augment
    augment.SCALE_RANGE = (1 - 0.1 * strength, 1 + 0.1 * strength)
    augment.SHIFT_MAX = 0.1 * strength
    augment.ROTATION_MAX_DEG = 10.0 * strength
    augment.NOISE_SIGMA = 0.01 * strength
    augment.SPEED_RANGE = (1 - 0.2 * strength, 1 + 0.25 * strength)


def _conv_block(x, f, k, l2):
    from tensorflow.keras import layers, regularizers
    x = layers.Conv1D(f, k, padding="same", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def _build_cnn(T, C, n_classes, cfg, total_steps):
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers
    f, l2 = cfg["filters"], cfg["l2"]
    inp = layers.Input((T, C))
    x = inp
    for filt, k in [(f, cfg["kernel"]), (2 * f, 3)]:
        x = _conv_block(x, filt, k, l2)
        x = _conv_block(x, filt, k, l2)
        x = layers.MaxPool1D(2)(x)
        x = layers.SpatialDropout1D(cfg["spatial"])(x)
    x = _conv_block(x, 4 * f, 3, l2)
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    x = layers.Dropout(cfg["drop"])(x)
    x = layers.Dense(cfg["dense"], activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(max(cfg["drop"] - 0.1, 0.2))(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out)
    lr = keras.optimizers.schedules.CosineDecay(cfg["lr"], decay_steps=total_steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=cfg["smooth"]),
                  metrics=["accuracy"])
    return model


def train_cnn_one(cfg, X_raw, y_raw, eval_sets, epochs, seed):
    """Your train_one: returns (model, [proba for each set in eval_sets], scale)."""
    import gc
    from augment import augment_batch
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    _set_aug(cfg["aug"])
    X_aug, y_aug = augment_batch(X_raw, y_raw, copies=cfg["copies"], seed=seed)
    Xa, ya = np.concatenate([X_raw, X_aug]), np.concatenate([y_raw, y_aug])
    s = X_raw.reshape(-1, ec.N_FEATURES).std(0).astype(np.float32) + 1e-6  # training data only
    Pa = cnn_prep(Xa, s)
    Ya = keras.utils.to_categorical(ya, ec.N_CLASSES)
    steps = epochs * int(np.ceil(len(Pa) / cfg["batch"]))
    model = _build_cnn(Pa.shape[1], Pa.shape[2], ec.N_CLASSES, cfg, steps)
    model.fit(Pa, Ya, epochs=epochs, batch_size=cfg["batch"], verbose=0)
    probs = [model.predict(cnn_prep(Xe, s), verbose=0) for Xe in eval_sets]
    keras.backend.clear_session()
    gc.collect()
    return model, probs, s


# =============================================================================
# make_features for the SVM, extracted from a notebook
# =============================================================================
_NB_SKIP = {".venv", "venv", ".git", "__pycache__", ".idea", "node_modules",
            ".ipynb_checkpoints", "raw", "results"}
_SAFE_CALLS = {"np", "numpy", "math", "range", "len", "int", "float", "tuple", "list", "dict",
               "set", "slice", "sorted", "abs", "min", "max", "sum"}
_TARGET = "make_features"


def find_notebooks(root):
    """Notebooks under root that define make_features, newest first."""
    hits = []
    for p in Path(root).rglob("*.ipynb"):
        if _NB_SKIP & set(p.parts):
            continue
        try:
            if "def " + _TARGET + "(" in p.read_text(encoding="utf-8", errors="ignore"):
                hits.append(p)
        except OSError:
            pass
    return sorted(hits, key=lambda p: p.stat().st_mtime, reverse=True)


def _code_cells(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell["source"]
        src = "".join(src) if isinstance(src, list) else src
        yield "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _safe_value(value):
    """Assignments that load data or train something are not copied."""
    for n in ast.walk(value):
        if isinstance(n, ast.Call):
            root = n.func
            while isinstance(root, ast.Attribute):
                root = root.value
            if not (isinstance(root, ast.Name) and root.id in _SAFE_CALLS):
                return False
    return True


def build_feature_source(path):
    """Source code of make_features plus the helpers, constants and imports it needs."""
    defs, imports, order = {}, {}, 0
    for src in _code_cells(path):
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in tree.body:
            text, order = ast.get_source_segment(src, node), order + 1
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defs[node.name] = (order, text, node)
            elif isinstance(node, ast.Assign) and _safe_value(node.value):
                for t in node.targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            defs[n.id] = (order, text, node)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    imports[(a.asname or a.name).split(".")[0]] = (order, text)
    if _TARGET not in defs:
        raise ValueError(f"{_TARGET} not found in {path}")
    need_defs, need_imports, todo = {}, {}, [_TARGET]
    while todo:
        name = todo.pop()
        if name in need_defs or name not in defs:
            continue
        need_defs[name] = defs[name]
        for used in _names(defs[name][2]):
            if used in defs and used not in need_defs:
                todo.append(used)
            if used in imports:
                need_imports[used] = imports[used]
    parts = [f"# Generated from {Path(path).name}", "import numpy as np"]
    for _, text in sorted(need_imports.values()):
        if text not in parts:
            parts.append(text)
    unique = {order: text for order, text, _ in need_defs.values()}
    parts += [""] + [unique[k] + "\n" for k in sorted(unique)]
    return "\n".join(parts), sorted(need_defs)


def make_features_from_notebooks(root):
    """Return make_features taken from the newest notebook under root that defines it, or None."""
    found = find_notebooks(root)
    if not found:
        return None
    code, _ = build_feature_source(found[0])
    ns = {"__name__": "svm_features_from_notebook"}
    exec(compile(code, str(found[0]), "exec"), ns)
    get_logger("utils_eval").warning("make_features taken from notebook %s", found[0].name)
    return ns[_TARGET]


def extract_features_cli(argv):
    """python utils_eval.py extract-features [notebook.ipynb] : writes svm_features.py and tests it."""
    nb = Path(argv[0]) if argv else None
    if nb is None:
        found = find_notebooks(ec.PROJECT_DIR)
        if not found:
            raise SystemExit("No notebook defining make_features found. Pass its path.")
        nb = found[0]
    code, names = build_feature_source(nb)
    out = ec.PROJECT_DIR / "svm_features.py"
    out.write_text(code, encoding="utf-8")
    print(f"Wrote {out} ({', '.join(names)})")
    try:
        ns = {}
        exec(compile(code, str(out), "exec"), ns)
        X = np.random.default_rng(0).normal(size=(3, ec.SEQ_LEN, ec.N_FEATURES)).astype(np.float32)
        try:
            o = np.asarray(ns[_TARGET](X))
            assert o.ndim == 2 and len(o) == 3
            mode = "whole batch"
        except Exception:
            o = np.stack([np.asarray(ns[_TARGET](w)).reshape(-1) for w in X])
            mode = "one window at a time"
        print(f"Test call OK ({mode}): output shape {o.shape}. Your SVM expects 872 features.")
    except Exception:
        print("Written, but the test call failed: the function needs something from another cell. "
              "Open svm_features.py and paste what is missing.\n")
        traceback.print_exc(file=sys.stdout)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "extract-features":
        extract_features_cli(sys.argv[2:])
    else:
        print(__doc__)