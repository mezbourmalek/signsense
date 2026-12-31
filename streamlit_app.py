import sys
import html
import time
import threading
from pathlib import Path
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st

# Ask Windows not to slow this process down in the background
if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG),
                    ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = PowerThrottling(1, 1, 0)
    kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(), 4,
        ctypes.byref(state), ctypes.sizeof(state))
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00008000)  # above normal


# =========================================================
# PATHS AND IMPORTS
# =========================================================

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "1D-Cnn App"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))

import config
from features import extract_from_mediapipe, preprocess_sample
from smoothing import Smoother


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SignSense",
    page_icon="🤟",
    layout="wide"
)

SEQUENCE_LENGTH = config.SEQUENCE_LENGTH
FEATURES_PER_FRAME = config.FEATURES_PER_FRAME

MODEL_DIR = ROOT / "Model results" / "1D-CNN"

MODEL_FILES = [
    "B2_seed100.keras",
    "B2_seed101.keras",
    "B2_seed102.keras",
    "B2_seed103.keras",
    "B2_seed104.keras",
]

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
INFER_INTERVAL = 0.05
# Same recognition settings as app.py
SMOOTH_AGREE = 3       # predictions in a row that must agree
SMOOTH_COOLDOWN = 1.5
PREDICT_EVERY = 5      # predict every N processed frames
HAND_MEMORY = 10       # a hand seen in the last N frames counts as active
MIN_CONFIDENCE = 0.7   # minimum confidence to add a word to the sentence


# =========================================================
# STYLE
# =========================================================

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&display=swap');
.stApp {background:#F6F7FB; color:#1B1F3B; font-family:'Atkinson Hyperlegible',system-ui,sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1750px; padding:2.2rem 2.5rem;}
.stApp h1,.stApp p,.stApp label,.stApp summary,.word,.caption {font-family:'Atkinson Hyperlegible',system-ui,sans-serif;}
.stApp label p, [data-testid="stExpander"] * {color:#1B1F3B;}
[data-testid="stExpander"] {background:#fff; border-radius:12px;}
.stButton button {border-radius:10px; min-height:2.75rem;}
.stButton button[kind="primary"] {background:#0F7F70; border-color:#0F7F70; color:#fff;}
.stButton button[kind="secondary"] {background:#fff; color:#1B1F3B; border:1px solid #C9CDE3;}
.title {font-size:46px; font-weight:700; line-height:1.1;}
.sub {font-size:18px; color:#565B7E; margin:4px 0 8px;}
.video, .idle {width:100%; aspect-ratio:4/3; max-height:72vh; border-radius:18px; background:#1B1F3B; display:block;}
.video {object-fit:contain;}
.idle {display:flex; align-items:center; justify-content:center; color:#E7E9F6; font-size:24px;}
.caption {background:#1B1F3B; color:#fff; border-radius:14px; padding:18px 24px; margin-top:12px;
  min-height:86px; font-size:34px; font-weight:700; text-align:center; overflow-wrap:anywhere;}
.caption span {color:#AEB3D6; font-size:20px; font-weight:400;}
.panel {background:#fff; border:1px solid #E1E4F2; border-radius:18px; padding:26px;}
.word {font-size:60px; font-weight:700; line-height:1.1; margin-bottom:8px; overflow-wrap:anywhere;}
.row {display:flex; justify-content:space-between; font-size:17px; margin:16px 0 6px;}
.bar {height:10px; background:#E7E9F6; border-radius:5px; overflow:hidden;}
.bar div {height:100%; background:#0F9D8A;}
.note {font-size:15px; color:#565B7E; margin-top:10px;}
.chip {display:inline-block; background:#E7E9F6; border-radius:20px; padding:6px 14px; margin:4px; font-size:16px;}
</style>""", unsafe_allow_html=True)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource(show_spinner="Loading the five CNN models...")
def load_models():

    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass

    models = []

    for filename in MODEL_FILES:

        path = MODEL_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Model not found: {path}"
            )

        model = tf.keras.models.load_model(
            str(path),
            compile=False
        )

        expected_shape = (
            SEQUENCE_LENGTH,
            FEATURES_PER_FRAME
        )

        if tuple(model.input_shape[1:]) != expected_shape:
            raise ValueError(
                f"Wrong input shape in {filename}: "
                f"{model.input_shape}"
            )

        if model.output_shape[-1] != len(config.WORDS):
            raise ValueError(
                f"Wrong output shape in {filename}: "
                f"{model.output_shape}"
            )

        models.append(model)

    @tf.function(reduce_retracing=True)
    def ensemble(batch):

        outputs = [
            model(batch, training=False)
            for model in models
        ]

        return tf.reduce_mean(
            tf.stack(outputs, axis=0),
            axis=0
        )

    def predict(sample):

        tensor = tf.convert_to_tensor(
            sample,
            dtype=tf.float32
        )

        return ensemble(tensor).numpy()[0]

    dummy = np.zeros(
        (1, SEQUENCE_LENGTH, FEATURES_PER_FRAME),
        dtype=np.float32
    )

    predict(dummy)

    return predict


# =========================================================
# CAMERA CONTROLLER
# =========================================================

class SignSenseCamera:

    def __init__(self, predict_fn, camera_index=0):

        self.predict_fn = predict_fn
        self.camera_index = camera_index

        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.camera_thread = None
        self.inference_thread = None

        self.frame_jpeg = None

        # The last 30 frames, and the window waiting to be predicted
        self.buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.hand_recent = deque(maxlen=HAND_MEMORY)
        self.frames_seen = 0
        self.smoother = Smoother(SMOOTH_AGREE, MIN_CONFIDENCE, SMOOTH_COOLDOWN)
        self.pending = None

        self.sentence = []

        self.current_word = "Waiting..."
        self.confidence = 0.0
        self.top_predictions = []

        self.confirmed_word = "No word confirmed yet"
        self.confirmed_confidence = 0.0

        self.camera_status = "Not started"
        self.prediction_status = "Waiting for camera"

        self.error = None

        self.fps = 0.0
        self.infer_ms = 0.0

        self.frame_count = 0
        self.last_frame_time = None
        self.last_jpeg_time = None
        self.last_infer_frame = -1

        self.selected_camera = None

    # -----------------------------------------------------

    def is_active(self):

        camera_alive = (
            self.camera_thread is not None
            and self.camera_thread.is_alive()
        )

        inference_alive = (
            self.inference_thread is not None
            and self.inference_thread.is_alive()
        )

        return camera_alive or inference_alive

    # -----------------------------------------------------

    def start(self):

        if self.is_active():
            return False

        self.stop_event.clear()

        with self.lock:

            self.frame_jpeg = None
            self.frame_count = 0
            self.last_frame_time = None
            self.last_jpeg_time = None

            self.error = None
            self.fps = 0.0

            self.buffer.clear()
            self.pending = None

            self.camera_status = "Opening camera..."
            self.prediction_status = "Waiting for frames"

        self.camera_thread = threading.Thread(
            target=self._camera_loop,
            daemon=True,
            name="SignSenseCamera"
        )

        self.inference_thread = threading.Thread(
            target=self._inference_loop,
            daemon=True,
            name="SignSenseInference"
        )

        self.camera_thread.start()
        self.inference_thread.start()

        return True

    # -----------------------------------------------------

    def stop(self):

        self.stop_event.set()

        current = threading.current_thread()

        if (
            self.camera_thread is not None
            and self.camera_thread is not current
            and self.camera_thread.is_alive()
        ):
            self.camera_thread.join(timeout=5)

        if (
            self.inference_thread is not None
            and self.inference_thread is not current
            and self.inference_thread.is_alive()
        ):
            self.inference_thread.join(timeout=5)

        with self.lock:

            if not self.is_active():
                self.camera_status = "Stopped"
                self.prediction_status = "Stopped"

    # -----------------------------------------------------

    def _open_camera(self):

        for index in (self.camera_index,):

            if self.stop_event.is_set():
                return None

            cap = cv2.VideoCapture(
                index,
                cv2.CAP_DSHOW
            )

            if not cap.isOpened():
                cap.release()
                continue

            # Same picture size as app.py
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

            success, test_frame = cap.read()

            if success and test_frame is not None:

                with self.lock:
                    self.selected_camera = index

                return cap

            cap.release()

        return None

    # -----------------------------------------------------

    def _camera_loop(self):
        """Read and display frames. MediaPipe runs in its own thread."""

        cap = None
        worker = None

        try:

            cap = self._open_camera()

            if cap is None:
                raise RuntimeError(
                    f"Could not open camera {self.camera_index}, "
                    "or the camera did not return a frame."
                )

            if self.stop_event.is_set():
                return

            with self.lock:
                self.latest_frame = None
                self.results = None
                self.mediapipe_ms = 0.0
                self.camera_status = "Camera connected"

            self.new_frame = threading.Event()

            worker = threading.Thread(
                target=self._mediapipe_loop,
                daemon=True,
                name="SignSenseMediaPipe"
            )
            worker.start()

            drawing = mp.solutions.drawing_utils
            holistic_api = mp.solutions.holistic

            failures = 0

            while not self.stop_event.is_set():

                success, frame = cap.read()

                if not success or frame is None:

                    failures += 1

                    if failures >= 50:
                        raise RuntimeError(
                            "Camera stopped returning frames."
                        )

                    self.stop_event.wait(0.05)
                    continue

                failures = 0

                frame = cv2.resize(
                    frame,
                    (FRAME_WIDTH, FRAME_HEIGHT),
                    interpolation=cv2.INTER_AREA
                )

                now = time.monotonic()

                with self.lock:

                    if self.last_frame_time is not None:

                        delta = now - self.last_frame_time

                        if delta > 0:

                            instant_fps = 1.0 / delta

                            if self.fps == 0:
                                self.fps = instant_fps
                            else:
                                self.fps = (
                                    0.85 * self.fps
                                    + 0.15 * instant_fps
                                )

                    self.last_frame_time = now
                    self.frame_count += 1

                    # Clean copy for MediaPipe, before anything is drawn
                    self.latest_frame = (frame.copy(), now)

                    results = self.results
                    status = self.camera_status
                    mediapipe_ms = self.mediapipe_ms
                    current_fps = self.fps

                self.new_frame.set()

                # Draw the most recent landmarks

                if results is not None:

                    for landmarks, connections in (
                        (results.pose_landmarks, holistic_api.POSE_CONNECTIONS),
                        (results.left_hand_landmarks, holistic_api.HAND_CONNECTIONS),
                        (results.right_hand_landmarks, holistic_api.HAND_CONNECTIONS)
                    ):

                        if landmarks is not None:
                            drawing.draw_landmarks(frame, landmarks, connections)

                encoded, jpeg = cv2.imencode(
                    ".jpg",
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 80]
                )

                if encoded:

                    with self.lock:
                        self.frame_jpeg = jpeg.tobytes()
                        self.last_jpeg_time = time.monotonic()

        except Exception as error:

            with self.lock:

                self.error = f"{type(error).__name__}: {error}"
                self.camera_status = "Camera error"

            print("\nSignSense camera error:")
            print(self.error)

        finally:

            # Stop the other threads whenever the camera exits.
            self.stop_event.set()

            if worker is not None:
                worker.join(timeout=5)

            if cap is not None:
                cap.release()

            with self.lock:

                if self.error is None:
                    self.camera_status = "Camera stopped"

    # -----------------------------------------------------

    def _mediapipe_loop(self):
        """Always process the newest frame, skipping the ones in between."""

        try:

            with mp.solutions.holistic.Holistic(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            ) as holistic:

                while not self.stop_event.is_set():

                    if not self.new_frame.wait(0.1):
                        continue

                    self.new_frame.clear()

                    with self.lock:
                        frame, captured = self.latest_frame

                    started = time.perf_counter()

                    results = holistic.process(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    )

                    elapsed = (time.perf_counter() - started) * 1000

                    has_hand = (
                        results.left_hand_landmarks is not None
                        or results.right_hand_landmarks is not None
                    )

                    features = np.asarray(
                        extract_from_mediapipe(results),
                        dtype=np.float32
                    )

                    with self.lock:

                        self.results = results
                        self.mediapipe_ms = elapsed

                        self._add_frame(features, has_hand)

                        if has_hand:
                            self.camera_status = (
                                "Hands detected"
                            )
                        else:
                            self.camera_status = "Show your hands"

        except Exception as error:

            with self.lock:

                self.error = f"{type(error).__name__}: {error}"
                self.camera_status = "MediaPipe error"

            print("\nSignSense MediaPipe error:")
            print(self.error)

            self.stop_event.set()

    # -----------------------------------------------------

    def _inference_loop(self):

        while not self.stop_event.is_set():

            try:
                self._infer_once()

            except Exception as error:

                with self.lock:

                    self.error = (
                        f"{type(error).__name__}: {error}"
                    )

                    self.prediction_status = "Prediction error"

                print("\nSignSense prediction error:")
                print(self.error)

            self.stop_event.wait(INFER_INTERVAL)

    # -----------------------------------------------------

    def _infer_once(self):

        with self.lock:

            sample = self.pending
            self.pending = None

        if sample is None:
            return

        started = time.perf_counter()

        batch = preprocess_sample(sample)[None, ...]

        probabilities = np.asarray(
            self.predict_fn(batch),
            dtype=np.float32
        )

        elapsed = (time.perf_counter() - started) * 1000

        indices = np.argsort(probabilities)[-3:][::-1]

        top_three = [
            (config.WORDS[int(i)], float(probabilities[int(i)]))
            for i in indices
        ]

        word, confidence = top_three[0]

        with self.lock:

            # The hands left while the model was working
            if not any(self.hand_recent):
                return

            self.current_word = word
            self.confidence = confidence
            self.top_predictions = top_three
            self.infer_ms = elapsed
            self.prediction_status = f"Predicted from {len(sample)} frames"

            if self.smoother.update(word, confidence):

                self.confirmed_word = word
                self.confirmed_confidence = confidence
                self.sentence.append(word)

    # -----------------------------------------------------

    def _add_frame(self, features, has_hand):
        """Rolling window over the last 30 frames, as in app.py."""

        self.buffer.append(features)
        self.hand_recent.append(has_hand)
        self.frames_seen += 1

        if not any(self.hand_recent):
            self.smoother.reset()
            self.pending = None
            self.current_word = "Waiting..."
            self.confidence = 0.0
            self.top_predictions = []

        elif (len(self.buffer) == SEQUENCE_LENGTH
              and self.frames_seen % PREDICT_EVERY == 0):
            self.pending = np.stack(self.buffer)

    # -----------------------------------------------------

    def get_data(self):

        with self.lock:

            now = time.monotonic()

            frame_age = None
            jpeg_age = None

            if self.last_frame_time is not None:
                frame_age = now - self.last_frame_time

            if self.last_jpeg_time is not None:
                jpeg_age = now - self.last_jpeg_time

            return {
                "frame_jpeg": self.frame_jpeg,
                "camera_status": self.camera_status,
                "prediction_status": self.prediction_status,
                "error": self.error,
                "active": self.is_active(),
                "camera_thread_alive": (
                    self.camera_thread is not None
                    and self.camera_thread.is_alive()
                ),
                "inference_thread_alive": (
                    self.inference_thread is not None
                    and self.inference_thread.is_alive()
                ),
                "word": self.current_word,
                "confidence": self.confidence,
                "top": list(self.top_predictions),
                "confirmed": self.confirmed_word,
                "confirmed_confidence": self.confirmed_confidence,
                "sentence": list(self.sentence),
                "fps": self.fps,
                "infer_ms": self.infer_ms,
                "buffer_size": len(self.buffer),
                "added": self.smoother.locked,
                "hands": any(self.hand_recent),
                "frame_count": self.frame_count,
                "frame_age": frame_age,
                "jpeg_age": jpeg_age,
                "camera_index": self.selected_camera
            }

    # -----------------------------------------------------

    def delete_last(self):

        with self.lock:
            if self.sentence:
                self.sentence.pop()

    # -----------------------------------------------------

    def clear_sentence(self):

        with self.lock:

            self.sentence.clear()

            self.confirmed_word = "No word confirmed yet"
            self.confirmed_confidence = 0.0

    # -----------------------------------------------------

    def reset_recognition(self):

        with self.lock:

            self.buffer.clear()
            self.hand_recent.clear()
            self.smoother.reset()
            self.pending = None

            self.last_infer_frame = -1

            self.current_word = "Waiting..."
            self.confidence = 0.0
            self.top_predictions = []

            self.confirmed_word = "No word confirmed yet"
            self.confirmed_confidence = 0.0

            self.prediction_status = "Waiting for new frames"


# =========================================================
# LOAD MODELS
# =========================================================

try:

    predict_function = load_models()

except Exception as error:

    st.error(f"Model loading failed: {error}")
    st.stop()


# =========================================================
# VIDEO STREAM SERVER (CHANGED: video bypasses Streamlit reruns)
# =========================================================

@st.cache_resource
def start_stream_server():

    state = {"controller": None}

    class StreamHandler(BaseHTTPRequestHandler):

        def do_GET(self):

            self.send_response(200)
            self.send_header(
                "Content-Type",
                "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            last = None

            try:
                while True:

                    camera = state["controller"]

                    if camera is None or camera.stop_event.is_set():
                        break

                    with camera.lock:
                        jpeg = camera.frame_jpeg

                    if jpeg is not None and jpeg is not last:

                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                            + jpeg
                            + b"\r\n"
                        )

                        last = jpeg

                    time.sleep(0.065)   # about 15 pictures per second

            except ConnectionError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), StreamHandler)

    threading.Thread(
        target=server.serve_forever,
        daemon=True
    ).start()

    return state, server.server_port


# =========================================================
# SESSION STATE
# =========================================================

if "signsense_camera" not in st.session_state:
    st.session_state.signsense_camera = None

controller = st.session_state.signsense_camera


# =========================================================
# PAGE
# =========================================================

st.markdown(
    '<div class="title">🤟 SignSense</div>'
    '<div class="sub">American Sign Language signs turned into words, live.</div>',
    unsafe_allow_html=True
)

controller = st.session_state.signsense_camera
active = controller is not None and controller.is_active()

pick_col, button_col, _ = st.columns([1, 1.2, 4], vertical_alignment="bottom")

with pick_col:
    camera_index = st.selectbox(
        "Camera", [0, 1, 2, 3],
        key="signsense_camera_index", disabled=active
    )

with button_col:

    if not active:

        if st.button("▶ Start camera", key="signsense_start_camera",
                     type="primary", width="stretch"):

            if controller is not None:
                controller.stop()

                if controller.is_active():
                    st.error("The camera has not stopped yet. Wait a few seconds and try again.")
                    st.stop()

            controller = SignSenseCamera(predict_function, camera_index)
            st.session_state.signsense_camera = controller
            controller.start()
            st.rerun()

    elif st.button("■ Stop camera", key="signsense_stop_camera", width="stretch"):

        controller.stop()

        if not controller.is_active():
            st.session_state.signsense_camera = None

        st.rerun()


def bar(value):
    return f'<div class="bar"><div style="width:{value * 100:.0f}%"></div></div>'


@st.fragment(run_every=1.0)
def caption_bar():

    controller = st.session_state.signsense_camera

    if controller is None:
        return

    data = controller.get_data()
    sentence = html.escape(" ".join(data["sentence"]))

    st.markdown(
        f'<div class="caption">{sentence or "<span>Your sentence will appear here</span>"}</div>',
        unsafe_allow_html=True
    )

    undo_col, clear_col, reset_col = st.columns(3)

    if undo_col.button("⌫ Undo", key="signsense_undo_word", width="stretch"):
        controller.delete_last()

    if clear_col.button("Clear sentence", key="signsense_clear_sentence", width="stretch"):
        controller.clear_sentence()

    if reset_col.button("Reset", key="signsense_reset_recognition", width="stretch"):
        controller.reset_recognition()


@st.fragment(run_every=1.0)
def result_panel():

    controller = st.session_state.signsense_camera

    if controller is None:
        return

    data = controller.get_data()

    if data["error"]:
        st.error(data["error"])

    if data["added"]:
        note = "Added. Lower your hands before the next sign."
    elif data["hands"] and data["buffer_size"] < SEQUENCE_LENGTH:
        note = f"Getting ready: {data['buffer_size']} of {SEQUENCE_LENGTH} frames."
    elif data["hands"]:
        note = "Keep signing until the word is added."
    else:
        note = "Show your hands."

    score = data["confirmed_confidence"]

    if score > 0:
        word = html.escape(data["confirmed"])
        rows = f'<div class="row"><b>Confidence</b><span>{score * 100:.0f}%</span></div>{bar(score)}'
    else:
        word, rows = "...", ""

    st.markdown(
        f'<div class="panel"><div class="word">{word}</div>'
        f'<div class="note">{note}</div>{rows}</div>',
        unsafe_allow_html=True
    )

    with st.expander("Camera diagnostics"):
        st.write(f"Camera index: {data['camera_index']}")
        st.write(f"Video FPS: {data['fps']:.1f}")
        st.write(f"Prediction time: {data['infer_ms']:.0f} ms")
        st.write(f"Frames received: {data['frame_count']}")


stream_state, stream_port = start_stream_server()

controller = st.session_state.signsense_camera
stream_state["controller"] = controller

camera_col, result_col = st.columns([2.2, 1], gap="large")

with camera_col:

    if controller is None:
        st.markdown('<div class="idle">Press Start camera to begin</div>', unsafe_allow_html=True)
    else:
        st.markdown(
            f'<img class="video" src="http://127.0.0.1:{stream_port}/?v={id(controller)}">',
            unsafe_allow_html=True
        )
        caption_bar()

with result_col:

    if controller is None:
        st.markdown(
            '<div class="panel"><b>How to use it</b>'
            '<p>1. Keep your hands in view.<br>2. Repeat or hold one sign until the word is added.<br>'
            '3. Lower your hands before the next sign.</p></div>',
            unsafe_allow_html=True
        )
    else:
        result_panel()

    chips = "".join(f'<span class="chip">{html.escape(w)}</span>' for w in config.WORDS)
    st.markdown(
        f'<p style="margin-top:22px"><b>Signs you can try ({len(config.WORDS)})</b></p>{chips}',
        unsafe_allow_html=True
    )