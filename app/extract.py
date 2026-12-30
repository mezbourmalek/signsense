import numpy as np

# make config.py (repo root) importable when this file lives in app/
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def extract_frame(results):
    """MediaPipe Holistic results -> float32 array of shape (144,), NaN where missing."""
    out = np.full(config.FEATURES_PER_FRAME, np.nan, dtype=np.float32)

    for hand, block in ((results.left_hand_landmarks, config.LEFT_HAND_SLICE),
                        (results.right_hand_landmarks, config.RIGHT_HAND_SLICE)):
        if hand is not None:
            out[block] = np.array([[p.x, p.y, p.z] for p in hand.landmark],
                                  dtype=np.float32).ravel()

    if results.pose_landmarks is not None:
        lm = results.pose_landmarks.landmark
        out[config.POSE_SLICE] = np.array([[lm[i].x, lm[i].y, lm[i].z]
                                           for i in config.POSE_INDICES],
                                          dtype=np.float32).ravel()
    return out


def hand_visible(results):
    """True if at least one hand is detected."""
    return (results.left_hand_landmarks is not None or
            results.right_hand_landmarks is not None)
