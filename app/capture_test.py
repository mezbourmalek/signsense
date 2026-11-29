import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "2"

import time
import cv2

CAMERA_INDEX = 0

# 1) افتح الكاميرا أولاً (قبل MediaPipe)
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
ok = False
start = time.time()
while cap.isOpened() and time.time() - start < 5:
    ok, frame = cap.read()
    if ok:
        break
if not ok:
    cap.release()
    raise SystemExit("No frames from camera")
print("Camera OK", flush=True)

# 2) بعد نجاح الكاميرا فقط: حمّل MediaPipe
import mediapipe as mp
mp_holistic = mp.solutions.holistic
mp_draw = mp.solutions.drawing_utils

prev = time.time()
failures = 0

with mp_holistic.Holistic(min_detection_confidence=0.5,
                          min_tracking_confidence=0.5) as holistic:
    while True:
        ok, frame = cap.read()
        if not ok:
            failures += 1
            if failures > 30:
                print("Camera stopped giving frames", flush=True)
                break
            continue
        failures = 0

        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_draw.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)

        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now

        display = cv2.flip(frame, 1)   # القلب للعرض فقط
        cv2.putText(display, f"FPS: {fps:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("SignSense camera (q to quit)", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()