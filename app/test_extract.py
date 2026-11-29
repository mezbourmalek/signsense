"""Test of the live pipeline with the team's features.py.

Collects ~40 frames from the webcam, then checks:
  - each raw frame is (144,) and has NaN where a hand is missing (like the dataset)
  - preprocess_sample() returns (30, 144) with NO NaN
Run: python app/test_extract.py   (raise your hand during the test)
"""
import os

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "2"

import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# camera first, then mediapipe (this order works on this laptop)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
ok = False
start = time.time()
while cap.isOpened() and time.time() - start < 5:
    ok, frame = cap.read()
    if ok:
        break
if not ok:
    raise SystemExit("No frames from the camera")
print("Camera OK. Raise your hand now...", flush=True)

import numpy as np
import mediapipe as mp
from features import extract_from_mediapipe, preprocess_sample

frames, hands_seen = [], 0
with mp.solutions.holistic.Holistic() as holistic:
    while len(frames) < 40:
        ok, frame = cap.read()
        if not ok:
            continue
        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        vec = extract_from_mediapipe(results)
        assert vec.shape == (144,), vec.shape
        hands_seen += int(results.left_hand_landmarks is not None or
                          results.right_hand_landmarks is not None)
        frames.append(vec)
        time.sleep(0.03)
cap.release()

raw = np.asarray(frames, dtype=np.float32)
out = preprocess_sample(raw)
print(f"raw: {raw.shape}, NaN in raw: {int(np.isnan(raw).sum())}, frames with a hand: {hands_seen}/40")
print(f"preprocessed: {out.shape}, NaN after preprocessing: {int(np.isnan(out).sum())}")
print("OK" if out.shape == (30, 144) and not np.isnan(out).any() else "PROBLEM")
