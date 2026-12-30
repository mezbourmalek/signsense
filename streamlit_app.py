import sys
import time
import threading
from pathlib import Path
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st


# =========================================================
# PATHS AND IMPORTS
# =========================================================

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "1D-Cnn App"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))

import config
from features import extract_from_mediapipe, preprocess_sample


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

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
INFER_INTERVAL = 0.05
END_SILENCE = 0.6      # seconds without hands = the sign has ended
MIN_SIGN_FRAMES = 6    # ignore very short detections
MAX_SIGN_FRAMES = 150  # safety limit if hands never leave the picture
MIN_CONFIDENCE = 0.7   # minimum confidence to add a word to the sentence


# =========================================================
# STYLE
# =========================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    .result-card {
        padding: 15px;
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 12px;
        margin-bottom: 12px;
    }

    .result-label {
        color: #888;
        font-size: 13px;
        font-weight: bold;
        text-transform: uppercase;
    }

    .sentence-card {
        padding: 15px;
        border: 1px solid rgba(128,128,128,.25);
        border-radius: 12px;
        min-height: 60px;
        font-size: 20px;
        font-weight: 600;
        overflow-wrap: anywhere;
    }
    </style>
    """,
    unsafe_allow_html=True
)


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

    def __init__(self, predict_fn):

        self.predict_fn = predict_fn

        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.camera_thread = None
        self.inference_thread = None

        self.frame_jpeg = None

        # Frames of the sign being performed, and a finished sign
        self.buffer = []
        self.pending = None
        self.last_hand_time = None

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

        for index in (0, 1):

            if self.stop_event.is_set():
                return None

            cap = cv2.VideoCapture(
                index,
                cv2.CAP_DSHOW
            )

            if not cap.isOpened():
                cap.release()
                continue

            cap.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                FRAME_WIDTH
            )

            cap.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                FRAME_HEIGHT
            )

            cap.set(
                cv2.CAP_PROP_FPS,
                15
            )

            cap.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1
            )

            success, test_frame = cap.read()

            if success and test_frame is not None:

                with self.lock:
                    self.selected_camera = index

                return cap

            cap.release()

        return None

    # -----------------------------------------------------

    def _camera_loop(self):

        cap = None
        holistic = None

        try:

            cap = self._open_camera()

            if cap is None:
                raise RuntimeError(
                    "Could not open camera 0 or camera 1, "
                    "or the camera did not return a frame."
                )

            if self.stop_event.is_set():
                return

            holistic = mp.solutions.holistic.Holistic(
                static_image_mode=False,
                model_complexity=0,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )

            drawing = mp.solutions.drawing_utils
            holistic_api = mp.solutions.holistic

            failures = 0

            with self.lock:
                self.camera_status = "Camera connected"

            while not self.stop_event.is_set():

                success, frame = cap.read()

                if not success or frame is None:

                    failures += 1

                    with self.lock:
                        self.camera_status = (
                            f"Waiting for camera frame ({failures})"
                        )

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

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = holistic.process(rgb)

                has_hand = (
                    results.left_hand_landmarks is not None
                    or results.right_hand_landmarks is not None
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

                features = np.asarray(
                    extract_from_mediapipe(results),
                    dtype=np.float32
                )

                with self.lock:

                    self._add_frame(features, has_hand, now)

                    if has_hand:
                        self.camera_status = (
                            f"Recording sign: {len(self.buffer)} frames"
                        )
                    else:
                        self.camera_status = "Show your hands"

                    current_fps = self.fps

                # Draw landmarks

                for landmarks, connections in (
                    (
                        results.pose_landmarks,
                        holistic_api.POSE_CONNECTIONS
                    ),
                    (
                        results.left_hand_landmarks,
                        holistic_api.HAND_CONNECTIONS
                    ),
                    (
                        results.right_hand_landmarks,
                        holistic_api.HAND_CONNECTIONS
                    )
                ):

                    if landmarks is not None:

                        drawing.draw_landmarks(
                            frame,
                            landmarks,
                            connections
                        )

                cv2.putText(
                    frame,
                    self.camera_status[:40],
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (70, 230, 170),
                    1,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    f"FPS: {current_fps:.1f}",
                    (8, 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

                encoded, jpeg = cv2.imencode(
                    ".jpg",
                    frame,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        80
                    ]
                )

                if encoded:

                    with self.lock:
                        self.frame_jpeg = jpeg.tobytes()
                        self.last_jpeg_time = time.monotonic()

        except Exception as error:

            with self.lock:

                self.error = (
                    f"{type(error).__name__}: {error}"
                )

                self.camera_status = "Camera error"

            print("\nSignSense camera error:")
            print(self.error)

        finally:

            # Stop inference whenever camera exits.
            self.stop_event.set()

            if holistic is not None:
                try:
                    holistic.close()
                except Exception:
                    pass

            if cap is not None:
                cap.release()

            with self.lock:

                if self.error is None:
                    self.camera_status = "Camera stopped"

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

            self.current_word = word
            self.confidence = confidence
            self.top_predictions = top_three
            self.infer_ms = elapsed
            self.prediction_status = f"Predicted from {len(sample)} frames"

            if confidence >= MIN_CONFIDENCE:

                self.confirmed_word = word
                self.confirmed_confidence = confidence
                self.sentence.append(word)

    # -----------------------------------------------------

    def _add_frame(self, features, has_hand, now):
        """Collect one whole sign: from hands appearing until they leave."""

        if has_hand:
            self.last_hand_time = now

        # Once a sign has started, keep every frame (gaps included)
        if has_hand or self.buffer:
            self.buffer.append(features)

        if not self.buffer:
            return

        ended = now - self.last_hand_time >= END_SILENCE

        if ended or len(self.buffer) >= MAX_SIGN_FRAMES:

            frames = self.buffer

            # Drop the empty frames after the hands left
            while frames and np.isnan(frames[-1][:126]).all():
                frames.pop()

            if len(frames) >= MIN_SIGN_FRAMES:
                self.pending = np.stack(frames)

            self.buffer = []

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

                    time.sleep(0.03)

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
# HEADER
# =========================================================

st.title("🤟 SignSense")

st.caption(
    "American Sign Language — Live Recognition"
)

st.divider()


# =========================================================
# CAMERA CONTROLS
# =========================================================

controller = st.session_state.signsense_camera

active = (
    controller is not None
    and controller.is_active()
)

if not active:

    if st.button(
        "▶ Start camera",
        key="signsense_start_camera",
        type="primary",
        use_container_width=True
    ):

        if controller is not None:

            controller.stop()

            if controller.is_active():

                st.error(
                    "The previous camera threads have not stopped yet. "
                    "Wait a few seconds and try again."
                )

                st.stop()

        controller = SignSenseCamera(
            predict_function
        )

        st.session_state.signsense_camera = controller

        controller.start()
        st.rerun()

else:

    if st.button(
        "■ Stop camera",
        key="signsense_stop_camera",
        use_container_width=True
    ):

        controller.stop()

        if not controller.is_active():
            st.session_state.signsense_camera = None

        st.rerun()


# =========================================================
# LIVE DASHBOARD
# =========================================================

# Only the text results refresh here
@st.fragment(run_every=0.5)
def live_dashboard():

    controller = st.session_state.signsense_camera

    if controller is None:

        st.info(
            "Press Start camera to begin."
        )

        return

    data = controller.get_data()

    with st.container():

        st.caption(
            data["camera_status"]
        )

        if data["error"]:
            st.error(data["error"])

        with st.expander("Camera diagnostics"):

            st.write(
                f"Frames received: {data['frame_count']}"
            )

            st.write(
                f"Camera index: {data['camera_index']}"
            )

            st.write(
                f"Camera thread alive: "
                f"{data['camera_thread_alive']}"
            )

            st.write(
                f"Inference thread alive: "
                f"{data['inference_thread_alive']}"
            )

            if data["frame_age"] is not None:

                st.write(
                    f"Last frame age: "
                    f"{data['frame_age']:.2f} seconds"
                )

            if data["jpeg_age"] is not None:

                st.write(
                    f"Last displayed image age: "
                    f"{data['jpeg_age']:.2f} seconds"
                )

    # PREDICTIONS

    with st.container():

        st.subheader("Current prediction")

        st.markdown(
            f"## {data['word']}"
        )

        st.metric(
            "Confidence",
            f"{data['confidence'] * 100:.1f}%"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Camera FPS",
            f"{data['fps']:.1f}"
        )

        col2.metric(
            "Prediction time",
            f"{data['infer_ms']:.0f} ms"
        )

        st.caption(
            data["prediction_status"]
        )

        st.caption(
            f"Frames in current sign: {data['buffer_size']}"
        )

        st.divider()

        st.subheader("Top 3 predictions")

        if data["top"]:

            for word, confidence in data["top"]:

                st.write(
                    f"**{word}** — {confidence * 100:.1f}%"
                )

                st.progress(
                    max(0.0, min(1.0, confidence))
                )

        else:

            st.caption(
                "Waiting for predictions..."
            )

        st.divider()

        st.subheader("Last confirmed word")

        st.markdown(
            f"### {data['confirmed']}"
        )

        st.divider()

        st.subheader("Recognized sentence")

        sentence = " ".join(
            data["sentence"]
        )

        if sentence:

            st.markdown(
                f'<div class="sentence-card">{sentence}</div>',
                unsafe_allow_html=True
            )

        else:

            st.info(
                "No words recognized yet."
            )

        st.caption(
            f"{len(data['sentence'])} word(s)"
        )

        undo_col, clear_col, reset_col = st.columns(3)

        with undo_col:

            if st.button(
                "⌫ Undo",
                key="signsense_undo_word",
                use_container_width=True
            ):

                controller.delete_last()

        with clear_col:

            if st.button(
                "Clear",
                key="signsense_clear_sentence",
                use_container_width=True
            ):

                controller.clear_sentence()

        with reset_col:

            if st.button(
                "Reset",
                key="signsense_reset_recognition",
                use_container_width=True
            ):

                controller.reset_recognition()


stream_state, stream_port = start_stream_server()

controller = st.session_state.signsense_camera
stream_state["controller"] = controller

if controller is None:

    st.info("Press Start camera to begin.")

else:

    camera_col, result_col = st.columns([1.2, 1])

    with camera_col:

        st.subheader("Live camera")

        st.markdown(
            f'<img src="http://127.0.0.1:{stream_port}/?v={id(controller)}" '
            f'style="width:100%">',
            unsafe_allow_html=True
        )

    with result_col:
        live_dashboard()


# =========================================================
# MODEL INFORMATION
# =========================================================

with st.expander("Model information"):

    st.write(
        f"Models: {len(MODEL_FILES)}"
    )

    st.write(
        f"Vocabulary: {len(config.WORDS)} words"
    )

    st.write(
        f"Sequence length: {SEQUENCE_LENGTH}"
    )

    st.write(
        f"Features per frame: {FEATURES_PER_FRAME}"
    )
