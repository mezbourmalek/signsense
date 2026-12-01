
"""Load train / validation / test with the participant-based split.

Uses the project's load_data.py (load_split) so the split is exactly the one
defined in splits/split.json. On top of it this module attaches the quality
information needed for error analysis (hand_frames, sequence_ids).

    from data_loader import load_splits
    data = load_splits()
    data["test"]["X"], data["test"]["y"], data["test"]["groups"], ...
"""

import json

import numpy as np

import eval_config as ec
from load_data import DEFAULT_SPLIT, SPLIT_NAMES, load_split

_CACHE = {}


def load_all_arrays():
    """All samples in the original order (used by split_comparison.py)."""
    d = ec.get_arrays_dir()
    return {
        k: np.load(d / f"{k}.npy")
        for k in ("X", "y", "groups", "hand_frames", "sequence_ids")
    }


def load_splits(min_hand_frames_train=0):
    """Return {"train"|"validation"|"test": dict(X, y, groups, hand_frames, sequence_ids)}."""

    if min_hand_frames_train in _CACHE:
        return _CACHE[min_hand_frames_train]

    arrays_dir = ec.get_arrays_dir()

    data = load_split(
        arrays_dir,
        with_groups=True,
        min_hand_frames_train=min_hand_frames_train
    )

    allv = load_all_arrays()

    with open(DEFAULT_SPLIT, encoding="utf-8") as f:
        ids = json.load(f)["groups"]

    out = {}

    for name in SPLIT_NAMES:
        X, y, g = data[name]

        mask = np.isin(allv["groups"], ids[name])

        if name == "train" and min_hand_frames_train:
            mask &= allv["hand_frames"] >= min_hand_frames_train

        # MODIFIED: Use allv["y"] instead of all_y.
        # all_y was never defined; the original labels are stored in allv["y"].
        if not np.array_equal(allv["y"][mask], y):
            raise RuntimeError(f"Label alignment failed for split '{name}'.")

        # load_split keeps the original order, so the same mask must give the same groups
        if not np.array_equal(allv["groups"][mask], g):
            raise RuntimeError(f"Metadata alignment failed for split '{name}'.")

        out[name] = dict(
            X=np.asarray(X, dtype=np.float32),
            y=np.asarray(y, dtype=int),
            groups=np.asarray(g),
            hand_frames=allv["hand_frames"][mask],
            sequence_ids=allv["sequence_ids"][mask]
        )

    for name, d in out.items():
        if d["X"].ndim != 3 or d["X"].shape[1:] != (ec.SEQ_LEN, ec.N_FEATURES):
            raise ValueError(f"{name}: unexpected X shape {d['X'].shape}")

        if d["y"].min() < 0 or d["y"].max() >= ec.N_CLASSES:
            raise ValueError(f"{name}: labels outside 0..{ec.N_CLASSES - 1}")

    _CACHE[min_hand_frames_train] = out

    return out


def describe(splits):
    return {
        n: dict(
            samples=int(len(d["y"])),
            participants=int(len(np.unique(d["groups"])))
        )
        for n, d in splits.items()
    }
