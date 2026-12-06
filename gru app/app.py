"""SignSense live demo (App Engineer).

Run from the repo root:   python app/app.py
Keys: q quit | r reset sentence + unlock | t toggle test mode | SPACE record (test mode)
      s toggle speech (optional: pip install pyttsx3)

Pipeline:
  webcam -> MediaPipe Holistic -> features.extract_from_mediapipe (144 values/frame)
  -> rolling buffer -> features.preprocess_sample ([30, 144]) -> model
  -> smoothing.Smoother (vote + lock + re-arm) -> display

Team contract: ALL preprocessing comes from features.py. Nothing is re-implemented here.
The class order comes from config.WORDS (same order as the training labels).
"""
import os

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "2"

import sys
import time
from collections import deque

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)   # config.py and features.py live in the repo root
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- settings
CAMERA_INDEX = 0
MODEL_PATH = os.path.join(ROOT, "models", "best_gru.keras")  # ask ML Engineer 1 for the real file
PREDICT_EVERY = 2          # run the model every N frames (saves CPU)
HAND_MEMORY = 10           # a hand seen in the last N frames counts as "active" (gates the model)

# --- Stability / lock settings (tune these) ---
SMOOTH_AGREE = 5           # identical confident predictions needed to accept a sign
SMOOTH_THRESHOLD = 0.7     # minimum confidence for a prediction to count as a vote
SMOOTH_TOLERANCE = 0       # outlier predictions tolerated inside the vote window
HAND_RELEASE_SECONDS = 0.8 # hands must be gone this long (continuously) to re-arm
SIGNER_NAME = "signer1"


def open_camera(index=CAMERA_INDEX, warmup_seconds=5):
    """Open the camera BEFORE importing mediapipe/tensorflow (this order fixed the
    'camera opens but gives no frames' problem on this laptop)."""
    attempts = [("DSHOW", cv2.CAP_DSHOW, False),
                ("DSHOW+MJPG", cv2.CAP_DSHOW, True),
                ("MSMF", cv2.CAP_MSMF, False)]
    for name, backend, use_mjpg in attempts:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        start = time.time()
        while time.time() - start < warmup_seconds:
            ok, frame = cap.read()
            if ok and frame is not None:
                print("Camera OK with:", name, flush=True)
                return cap
            time.sleep(0.05)
        cap.release()
    return None


class DummyModel:
    """Random probabilities, to test the interface before the real model exists."""

    def __init__(self, n_classes):
        self.n = n_classes

    def predict(self, x, verbose=0):
        import numpy as np
        return np.random.dirichlet(np.ones(self.n))[None, :]


def load_model(n_classes):
    if os.path.exists(MODEL_PATH):
        try:
            from tensorflow import keras
            print("Loading model:", MODEL_PATH, flush=True)
            return keras.models.load_model(MODEL_PATH)
        except Exception as err:   # PyTorch model, or TF problem: ask ML Engineer 1
            print(f"[WARN] Could not load the model ({err}). Using the dummy model.", flush=True)
    else:
        print("[WARN] No model file found: using the dummy model.", flush=True)
    return DummyModel(n_classes)


def draw_ui(display, shown_word, conf, status, hint, fps, sentence, test_info):
    """Only the accepted sign (or a status message) is shown. No raw predictions."""
    h, w = display.shape[:2]
    cv2.rectangle(display, (0, 0), (w, 95), (30, 30, 30), -1)
    cv2.putText(display, f"FPS: {fps:.0f}", (w - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    if shown_word:
        cv2.putText(display, f"Recognized: {shown_word.upper()}", (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.rectangle(display, (10, 50), (260, 64), (80, 80, 80), 1)
        cv2.rectangle(display, (10, 50), (10 + int(250 * conf), 64), (0, 200, 0), -1)
    else:
        cv2.putText(display, status, (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    if hint:
        cv2.putText(display, hint, (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
    cv2.rectangle(display, (0, h - 45), (w, h), (30, 30, 30), -1)
    cv2.putText(display, "Sentence: " + " ".join(sentence), (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if test_info:
        cv2.putText(display, test_info, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)


def main():
    cap = open_camera()
    if cap is None:
        raise SystemExit("No frames from the camera. Close other apps that use it and retry.")

    # Heavy imports AFTER the camera is open
    import numpy as np
    import mediapipe as mp
    import config
    from features import extract_from_mediapipe, preprocess_sample
    from smoothing import Smoother
    from test_mode import TestSession

    labels = list(config.WORDS)
    model = load_model(len(labels))
    smoother = Smoother(SMOOTH_AGREE, SMOOTH_THRESHOLD, HAND_RELEASE_SECONDS, SMOOTH_TOLERANCE)

    buffer = deque(maxlen=config.SEQUENCE_LENGTH)   # last 30 frames of 144 values
    hand_recent = deque(maxlen=HAND_MEMORY)
    sentence, test, tts, speak = [], None, None, False
    last_word, last_conf = "", 0.0                  # raw last prediction (test mode only, never displayed)
    frame_count, failures, prev = 0, 0, time.time()

    mp_holistic = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils

    with mp_holistic.Holistic(min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    print("Camera stopped giving frames.", flush=True)
                    break
                continue
            failures = 0
            frame_count += 1

            # RAW image to MediaPipe (never flip before it: left/right hands would swap)
            results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            buffer.append(extract_from_mediapipe(results))
            hands_now = (results.left_hand_landmarks is not None or
                         results.right_hand_landmarks is not None)
            hand_recent.append(hands_now)
            active = any(hand_recent)

            # Re-arm only after hands were gone for HAND_RELEASE_SECONDS in a row.
            # Then drop the old frames so the next sign starts from a clean buffer.
            if smoother.tick(hands_now):
                buffer.clear()

            if smoother.locked or not active:
                pass                                   # locked: ignore the model; no hands: nothing to analyse
            elif len(buffer) < config.SEQUENCE_LENGTH:
                pass                                   # still collecting frames ("Analyzing...")
            elif frame_count % PREDICT_EVERY == 0:
                sample = np.asarray(buffer, dtype=np.float32)          # [30, 144], NaN allowed
                x = preprocess_sample(sample)[None, ...]               # [1, 30, 144]
                probs = np.asarray(model.predict(x, verbose=0)[0])
                best = int(np.argmax(probs))
                last_word, last_conf = labels[best], float(probs[best])
                accepted = smoother.update(last_word, last_conf)
                if accepted and test is None:
                    sentence.append(accepted)
                    print("Accepted:", accepted, flush=True)
                    if speak and tts:
                        tts.say(accepted)
                        tts.runAndWait()

            for landmarks, connections in ((results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
                                           (results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS),
                                           (results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)):
                mp_draw.draw_landmarks(frame, landmarks, connections)

            now = time.time()
            fps = 1 / max(now - prev, 1e-6)
            prev = now

            # ---- what the user sees: ONE state at a time
            if smoother.locked:
                shown_word, conf, status = smoother.word, smoother.conf, ""
                hint = "Remove hands for next sign"
            elif active:
                shown_word, conf, status, hint = "", 0.0, "Analyzing...", ""
            else:
                shown_word, conf, status, hint = "", 0.0, "Waiting for sign", ""

            display = cv2.flip(frame, 1)   # mirror ONLY the displayed copy
            test_info = None
            if test:
                test_info = (f"TEST target: {test.target.upper()}  [SPACE=record]  "
                             f"acc {test.accuracy() * 100:.0f}% ({len(test.rows)})")
            draw_ui(display, shown_word, conf, status, hint, fps, sentence, test_info)
            cv2.imshow("SignSense (q to quit)", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                sentence.clear()
                smoother.reset()
            elif key == ord("t"):
                test = None if test else TestSession(labels, SIGNER_NAME)
                print("Test mode:", f"ON -> {test.path}" if test else "OFF", flush=True)
            elif key == ord(" ") and test and last_word:
                test.record(last_word, last_conf)
            elif key == ord("s"):
                if tts is None:
                    try:
                        import pyttsx3
                        tts = pyttsx3.init()
                    except Exception:
                        print("pyttsx3 not installed: pip install pyttsx3", flush=True)
                if tts:
                    speak = not speak
                    print("Speech:", "ON" if speak else "OFF", flush=True)

    cap.release()
    cv2.destroyAllWindows()
    if test:
        test.save()
        print(f"Live accuracy: {test.accuracy() * 100:.1f}%  ->  {test.path}", flush=True)


if __name__ == "__main__":
    main()