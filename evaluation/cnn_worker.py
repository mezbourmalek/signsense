
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def as_proba(values):
    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 2:
        raise ValueError(f"Invalid prediction shape: {values.shape}")

    if not np.isfinite(values).all():
        raise ValueError("CNN produced NaN or infinite predictions.")

    if values.min() < 0 or not np.allclose(
        values.sum(axis=1), 1.0, atol=1e-3
    ):
        values = values - values.max(axis=1, keepdims=True)
        values = np.exp(values)

    return values / values.sum(axis=1, keepdims=True)


def main(manifest_path):
    manifest = json.loads(
        Path(manifest_path).read_text(encoding="utf-8")
    )

    # Load all five models. Any failure stops the entire CNN evaluation.
    models = []
    total_params = 0

    if len(manifest["models"]) != 5:
        raise RuntimeError("CNN ensemble must contain exactly 5 models.")

    for model_path in manifest["models"]:
        model = tf.keras.models.load_model(
            model_path, compile=False
        )

        if model.input_shape[1:] != (30, 290):
            raise ValueError(
                f"Unexpected CNN input shape in {model_path}: "
                f"{model.input_shape}"
            )

        if model.output_shape[1:] != (15,):
            raise ValueError(
                f"Unexpected CNN output shape in {model_path}: "
                f"{model.output_shape}"
            )

        total_params += int(model.count_params())
        models.append(model)

    if len(models) != 5:
        raise RuntimeError("Not all five CNN models were loaded.")

    # Predict every requested split using the same loaded ensemble.
    for split_name, input_path in manifest["inputs"].items():
        X = np.load(input_path, allow_pickle=False)

        if X.ndim != 3 or X.shape[1:] != (30, 290):
            raise ValueError(
                f"Invalid input for {split_name}: {X.shape}"
            )

        model_probabilities = []

        for model in models:
            prediction = model.predict(
                X, batch_size=256, verbose=0
            )
            model_probabilities.append(as_proba(prediction))

        # Average the probabilities of the five models.
        proba = np.mean(model_probabilities, axis=0)
        proba /= proba.sum(axis=1, keepdims=True)

        y_pred = proba.argmax(axis=1)

        np.savez_compressed(
            manifest["outputs"][split_name],
            y_pred=y_pred.astype(np.int64),
            proba=proba.astype(np.float32)
        )

    metadata = {
        "n_models": len(models),
        "n_params": total_params,
        "tensorflow_version": tf.__version__
    }

    Path(manifest["metadata"]).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python cnn_worker.py manifest.json"
        )

    main(sys.argv[1])
