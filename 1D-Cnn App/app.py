"""SignSense live demo (App Engineer).

Run from the repo root:   python app/app.py
Keys: q quit | r reset sentence | t toggle test mode | SPACE record (test mode)
      s toggle speech (optional: pip install pyttsx3)

Pipeline:
  webcam -> MediaPipe Holistic -> features.extract_from_mediapipe (144 values/frame)
  -> rolling buffer -> features.preprocess_sample ([30, 144]) -> 1D-CNN (average of 5 models)
  -> smoothing.Smoother -> display

Models: models/B2_seed100.keras ... B2_seed104.keras (final 1D-CNN, raw input [30, 144]:
the model needs NO extra preprocessing, exactly what features.preprocess_sample returns).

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
MODEL_DIR = os.path.join(ROOT, "Model results", "1D-CNN")
MODEL_FILES = [f"B2_seed{s}.keras" for s in (100, 101, 102, 103, 104)]   # final 1D-CNN, 5 seeds
USE_ENSEMBLE = True        # True: average of the 5 models (more accurate, ~5x more compute)
                           # False: only the first model (faster, if the FPS is too low)
SMOOTH_AGREE, SMOOTH_THRESHOLD, SMOOTH_COOLDOWN = 5, 0.7, 1.5
SIGNER_NAME = "signer1"
PREDICT_EVERY = 2          # run the model every N frames (saves CPU)
HAND_MEMORY = 10           # a hand seen in the last N frames counts as "active"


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


class EnsembleModel:
    """Average of the probabilities of several Keras models.
    Same interface as a single model: predict(x) -> array (1, n_classes)."""

    def __init__(self, models):
        self.models = models

    def predict(self, x, verbose=0):
        import numpy as np
        # calling the model directly is much faster than model.predict() for one sample
        outs = [np.asarray(m(x, training=False)) for m in self.models]
        return np.mean(outs, axis=0)



def load_model(n_classes, input_shape):
    paths = [os.path.join(MODEL_DIR, f) for f in MODEL_FILES]

    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            "Missing B2 models:\n" + "\n".join(missing)
        )

    import numpy as np
    from tensorflow import keras

    models = []

    for p in paths:
        print("Loading model:", os.path.basename(p), flush=True)

        m = keras.models.load_model(p, compile=False)

        if tuple(m.input_shape[1:]) != tuple(input_shape):
            raise ValueError(
                f"Wrong input shape in {p}: {m.input_shape}"
            )

        if int(m.output_shape[-1]) != n_classes:
            raise ValueError(
                f"Wrong number of classes in {p}: {m.output_shape}"
            )

        models.append(m)

    model = EnsembleModel(models)

    model.predict(
        np.zeros((1, *input_shape), dtype=np.float32)
    )

    print(
        f"[OK] Loaded all {len(models)} B2 models successfully.",
        flush=True
    )

    return model


def draw_ui(display, word, conf, top3, fps, sentence, status, test_info):
    h, w = display.shape[:2]
    cv2.rectangle(display, (0, 0), (w, 110), (30, 30, 30), -1)
    cv2.putText(display, f"FPS: {fps:.0f}", (w - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    title = f"{word}  ({conf * 100:.0f}%)" if word else status
    cv2.putText(display, title, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.rectangle(display, (10, 48), (260, 62), (80, 80, 80), 1)
    cv2.rectangle(display, (10, 48), (10 + int(250 * conf), 62), (0, 200, 0), -1)
    if top3:
        text = "   ".join(f"{n} {p * 100:.0f}%" for n, p in top3)
        cv2.putText(display, text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    cv2.rectangle(display, (0, h - 45), (w, h), (30, 30, 30), -1)
    cv2.putText(display, "Sentence: " + " ".join(sentence), (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if test_info:
        cv2.putText(display, test_info, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)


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
    print("Classes (must match the training label order):", labels, flush=True)
    model = load_model(len(labels), (config.SEQUENCE_LENGTH, config.FEATURES_PER_FRAME))
    smoother = Smoother(SMOOTH_AGREE, SMOOTH_THRESHOLD, SMOOTH_COOLDOWN)

    buffer = deque(maxlen=config.SEQUENCE_LENGTH)   # last 30 frames of 144 values
    hand_recent = deque(maxlen=HAND_MEMORY)
    sentence, test, tts, speak = [], None, None, False
    word, conf, top3, status = "", 0.0, [], "waiting..."
    last_word, last_conf = "", 0.0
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
            print(
                "Left:", results.left_hand_landmarks is not None,
                "| Right:", results.right_hand_landmarks is not None
            )
            buffer.append(extract_from_mediapipe(results))
            hand_recent.append(results.left_hand_landmarks is not None or
                               results.right_hand_landmarks is not None)
            active = any(hand_recent)

            if not active:
                word, conf, top3, status = "", 0.0, [], "waiting..."
                smoother.reset()
            elif len(buffer) < config.SEQUENCE_LENGTH:
                word, conf, top3, status = "", 0.0, [], "collecting frames..."
            elif frame_count % PREDICT_EVERY == 0:
                #sample = np.asarray(buffer, dtype=np.float32)          # [30, 144], NaN allowed
                #x = preprocess_sample(sample)[None, ...]           # [1, 30, 144]
                #probs = np.asarray(model.predict(x, verbose=0)[0])


                sample = np.asarray(buffer, dtype=np.float32)

                # DEBUG: Before preprocessing
                print("\n========== BEFORE PREPROCESSING ==========")

                left = sample[:, :config.HAND_LANDMARKS * 3]
                right = sample[:, config.HAND_LANDMARKS * 3:config.HAND_LANDMARKS * 6]

                print("Left hand valid:", np.isfinite(left).sum(), "/", left.size)
                print("Right hand valid:", np.isfinite(right).sum(), "/", right.size)
                print("Total valid:", np.isfinite(sample).sum(), "/", sample.size)

                # Apply the original preprocessing
                processed = preprocess_sample(sample)

                # DEBUG: After preprocessing
                print("\n========== AFTER PREPROCESSING ==========")

                left_p = processed[:, :config.HAND_LANDMARKS * 3]
                right_p = processed[:, config.HAND_LANDMARKS * 3:config.HAND_LANDMARKS * 6]

                print("Left hand zeros:", np.mean(left_p == 0) * 100, "%")
                print("Right hand zeros:", np.mean(right_p == 0) * 100, "%")
                print("Total zeros:", np.mean(processed == 0) * 100, "%")

                x = processed[None, ...]
                probs = np.asarray(model.predict(x, verbose=0)[0])





                best = np.argsort(probs)[::-1][:3]
                top3 = [(labels[i], float(probs[i])) for i in best]
                word, conf = top3[0]
                last_word, last_conf = word, conf
                accepted = smoother.update(word, conf)
                print(
                    f"Prediction: {word} ({conf:.2f}) | "
                    f"Recent: {list(smoother.recent)} | "
                    f"Locked: {smoother.locked} | "
                    f"Accepted: {accepted}"
                )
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

            display = cv2.flip(frame, 1)   # mirror ONLY the displayed copy
            test_info = None
            if test:
                test_info = (f"TEST target: {test.target.upper()}  [SPACE=record]  "
                             f"acc {test.accuracy() * 100:.0f}% ({len(test.rows)})")
            draw_ui(display, word, conf, top3, fps, sentence, status, test_info)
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