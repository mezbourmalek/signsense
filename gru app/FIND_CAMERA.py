import os
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import time
import cv2

for name, backend in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]:
    cap = cv2.VideoCapture(1, backend)
    ok = False
    start = time.time()
    while cap.isOpened() and time.time() - start < 5:
        ok, _ = cap.read()
        if ok:
            break
    print(name, "opened:", cap.isOpened(), "frame:", ok, flush=True)
    cap.release()