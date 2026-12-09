"""
Shared helpers used by all evaluation scripts.

1. Results:
   out_dir, get_logger, save_json/csv/fig, df_to_markdown, set_seed.

2. SVM features:
   Automatically extracts make_features from a project notebook
   when svm_features.py is not available.

   To inspect or extract the function:
       python utils_eval.py extract-features [notebook.ipynb]

   If svm_features.py exists, it is used instead.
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

import matplotlib.pyplot as plt
import numpy as np

import eval_config as ec


# =============================================================================
# Results and output directories
# =============================================================================

def out_dir(name):
    """Return eval_results/<name>/ and create it if necessary."""
    directory = ec.RESULTS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_logger(name):
    """Create a console + eval_results/logs/<name>.log logger."""
    logger = logging.getLogger(f"signsense.{name}")

    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        "%H:%M:%S"
    )

    log_dir = ec.RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(
        log_dir / f"{name}.log",
        mode="a",
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class _Encoder(json.JSONEncoder):
    """Convert NumPy values into JSON-compatible values."""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)

        if isinstance(obj, np.floating):
            return None if np.isnan(obj) else float(obj)

        if isinstance(obj, np.ndarray):
            return obj.tolist()

        return super().default(obj)


def save_json(obj, path):
    """Save an object as a JSON file."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, cls=_Encoder)


def save_csv(df, path):
    """Save a DataFrame as a CSV file."""
    df.to_csv(path, index=False, encoding="utf-8")


def df_to_markdown(df, floatfmt="{:.4f}"):
    """Convert a DataFrame into a Markdown table."""

    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return "n/a"

            if float(value).is_integer() and abs(value) >= 100:
                return str(int(value))

            return floatfmt.format(value)

        return str(value).replace("|", "/")

    columns = [str(column) for column in df.columns]

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|"
    ]

    for _, row in df.iterrows():
        lines.append(
            "| " + " | ".join(fmt(value) for value in row.values) + " |"
        )

    return "\n".join(lines)


def save_fig(fig, path):
    """Save a Matplotlib figure and close it."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def safe_name(name):
    """Convert a name into a filesystem-friendly string."""
    return name.replace(" ", "_").replace("/", "_")


# =============================================================================
# SVM feature extraction from notebooks
# =============================================================================

_NB_SKIP = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".idea",
    "node_modules",
    ".ipynb_checkpoints",
    "raw",
    "results",
    "eval_results"
}

_SAFE_CALLS = {
    "np",
    "numpy",
    "math",
    "range",
    "len",
    "int",
    "float",
    "tuple",
    "list",
    "dict",
    "set",
    "slice",
    "sorted",
    "abs",
    "min",
    "max",
    "sum"
}

_TARGET = "make_features"


def find_notebooks(root):
    """Find notebooks defining make_features, newest first."""
    hits = []

    for path in Path(root).rglob("*.ipynb"):
        if _NB_SKIP.intersection(path.parts):
            continue

        try:
            content = path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            if f"def {_TARGET}(" in content:
                hits.append(path)

        except OSError:
            pass

    return sorted(
        hits,
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )


def _code_cells(path):
    """Yield Python source from code cells in a notebook."""
    notebook = json.loads(
        Path(path).read_text(encoding="utf-8")
    )

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue

        source = cell["source"]
        source = "".join(source) if isinstance(source, list) else source

        # Ignore notebook-specific commands.
        source = "\n".join(
            line
            for line in source.splitlines()
            if not line.lstrip().startswith(("%", "!"))
        )

        yield source


def _names(node):
    """Return all variable names referenced by an AST node."""
    return {
        item.id
        for item in ast.walk(node)
        if isinstance(item, ast.Name)
    }


def _safe_value(value):
    """Allow only simple assignments without unsafe function calls."""
    for node in ast.walk(value):
        if not isinstance(node, ast.Call):
            continue

        root = node.func

        while isinstance(root, ast.Attribute):
            root = root.value

        if not (
            isinstance(root, ast.Name)
            and root.id in _SAFE_CALLS
        ):
            return False

    return True


def build_feature_source(path):
    """
    Extract make_features and its required helpers,
    constants and imports from a notebook.
    """
    definitions = {}
    imports = {}
    order = 0

    for source in _code_cells(path):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        for node in tree.body:
            source_text = ast.get_source_segment(source, node)
            order += 1

            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions[node.name] = (
                    order,
                    source_text,
                    node
                )

            elif isinstance(node, ast.Assign) and _safe_value(node.value):
                for target in node.targets:
                    for item in ast.walk(target):
                        if isinstance(item, ast.Name):
                            definitions[item.id] = (
                                order,
                                source_text,
                                node
                            )

            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    imports[
                        (alias.asname or alias.name).split(".")[0]
                    ] = (
                        order,
                        source_text
                    )

    if _TARGET not in definitions:
        raise ValueError(f"{_TARGET} not found in {path}")

    required_definitions = {}
    required_imports = {}
    pending = [_TARGET]

    while pending:
        name = pending.pop()

        if name in required_definitions or name not in definitions:
            continue

        required_definitions[name] = definitions[name]

        for used_name in _names(definitions[name][2]):

            if (
                used_name in definitions
                and used_name not in required_definitions
            ):
                pending.append(used_name)

            if used_name in imports:
                required_imports[used_name] = imports[used_name]

    parts = [
        f"# Generated from {Path(path).name}",
        "import numpy as np"
    ]

    for _, source_text in sorted(required_imports.values()):
        if source_text not in parts:
            parts.append(source_text)

    unique_definitions = {
        item[0]: item[1]
        for item in required_definitions.values()
    }

    parts += [""]
    parts += [
        unique_definitions[key] + "\n"
        for key in sorted(unique_definitions)
    ]

    return "\n".join(parts), sorted(required_definitions)


def make_features_from_notebooks(root):
    """
    Load make_features from the newest notebook that defines it.

    Returns None if no suitable notebook is found.
    """
    found = find_notebooks(root)

    if not found:
        return None

    code, _ = build_feature_source(found[0])

    namespace = {
        "__name__": "svm_features_from_notebook"
    }

    exec(
        compile(code, str(found[0]), "exec"),
        namespace
    )

    get_logger("utils_eval").warning(
        "make_features taken from notebook %s",
        found[0].name
    )

    return namespace[_TARGET]


def extract_features_cli(argv):
    """
    Extract make_features from a notebook.

    Usage:
        python utils_eval.py extract-features [notebook.ipynb]
    """
    notebook_path = Path(argv[0]) if argv else None

    if notebook_path is None:
        found = find_notebooks(ec.PROJECT_DIR)

        if not found:
            raise SystemExit(
                "No notebook defining make_features found. "
                "Pass its path."
            )

        notebook_path = found[0]

    code, names = build_feature_source(notebook_path)

    output_path = ec.PROJECT_DIR / "svm_features.py"

    output_path.write_text(
        code,
        encoding="utf-8"
    )

    print(
        f"Wrote {output_path} ({', '.join(names)})"
    )

    try:
        namespace = {}

        exec(
            compile(code, str(output_path), "exec"),
            namespace
        )

        X = np.random.default_rng(0).normal(
            size=(3, ec.SEQ_LEN, ec.N_FEATURES)
        ).astype(np.float32)

        try:
            output = np.asarray(
                namespace[_TARGET](X)
            )

            assert output.ndim == 2 and len(output) == 3

            mode = "whole batch"

        except Exception:
            output = np.stack([
                np.asarray(
                    namespace[_TARGET](sample)
                ).reshape(-1)
                for sample in X
            ])

            mode = "one window at a time"

        print(
            f"Test call OK ({mode}): "
            f"output shape {output.shape}. "
            "Your SVM expects 872 features."
        )

    except Exception:
        print(
            "Written, but the test call failed: "
            "the function needs something from another cell. "
            "Open svm_features.py and paste what is missing.\n"
        )

        traceback.print_exc(file=sys.stdout)


# =============================================================================
# Command-line entry point
# =============================================================================

if __name__ == "__main__":

    if len(sys.argv) >= 2 and sys.argv[1] == "extract-features":
        extract_features_cli(sys.argv[2:])

    else:
        print(__doc__)
