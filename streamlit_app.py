
import html
import sys
import threading
import time
from collections import deque
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


st.set_page_config(
    page_title="SignSense | ASL Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed",
)


ROOT = Path(__file__).resolve().parent
SMOOTHING_DIR = ROOT / "1D-Cnn App"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SMOOTHING_DIR))

import config
from features import extract_from_mediapipe, preprocess_sample
from smoothing import Smoother


SEQUENCE_LENGTH = config.SEQUENCE_LENGTH
FEATURES_PER_FRAME = config.FEATURES_PER_FRAME

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
FRAME_RATE = 15

INFER_INTERVAL = 0.25
HAND_MEMORY = 10

SMOOTH_AGREE = 5
SMOOTH_THRESHOLD = 0.7
SMOOTH_COOLDOWN = 1.5

MODEL_DIR = ROOT / "Model results" / "1D-CNN"

MODEL_FILES = [
    "B2_seed100.keras",
    "B2_seed101.keras",
    "B2_seed102.keras",
    "B2_seed103.keras",
    "B2_seed104.keras",
]


st.markdown(
    """
    <style>
    .stApp {
        background: #0b1020;
        color: #edf2ff;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.5rem;
    }

    h1, h2, h3 {
        color: #edf2ff !important;
    }

    .ss-panel {
        background: #19243b;
        border: 1px solid rgba(164,180,214,.14);
        border-radius: 18px;
        padding: 18px;
        margin-bottom: 14px;
    }

    .ss-muted {
        color: #9ba9c4;
    }

    .ss-word {
        font-size: 2rem;
        font-weight: 800;
        color: white;
        margin-top: 8px;
    }

    .ss-confirmed {
        font-size: 1.7rem;
        font-weight: 800;
        color: #5ed6ae;
        margin-top: 8px;
    }

    .ss-sentence {
        min-height: 130px;
        padding: 20px;
        border-radius: 15px;
        background: #101a2d;
        color: white;
        font-size: 1.8rem;
        font-weight: 700;
        line-height: 1.5;
        overflow-wrap: anywhere;
    }

    div.stButton > button {
        border-radius: 12px;
        min-height: 42px;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_ensemble():

    import tensorflow as tf

    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        pass

    models = []

    for filename in MODEL_FILES:

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        model = tf.keras.models.load_model(
            str(model_path),
            compile=False
        )

        expected_input = (
            SEQUENCE_LENGTH,
            FEATURES_PER_FRAME
        )

        if tuple(model.input_shape[1:]) != expected_input:
            raise ValueError(
                f"Unexpected input shape in {filename}: "
                f"{model.input_shape}"
            )

        if model.output_shape[-1] != len(config.WORDS):
            raise ValueError(
                f"Unexpected output shape in {filename}: "
                f"{model.output_shape}"
            )

        models.append(model)

    @tf.function(reduce_retracing=True)
    def ensemble_call(batch):

        outputs = [
            model(batch, training=False)
            for model in models
        ]

        return tf.reduce_mean(
            tf.stack(outputs, axis=0),
            axis=0
        )

    def predict(batch):

        tensor = tf.convert_to_tensor(
            batch,
            dtype=tf.float32
        )

        return np.asarray(
            ensemble_call(tensor)
        )[0]

    predict(
        np.zeros(
            (
                1,
                SEQUENCE_LENGTH,
                FEATURES_PER_FRAME
            ),
            dtype=np.float32
        )
    )

    return predict


class SignSenseProcessor(VideoProcessorBase):

    def __init__(self, predict_fn, labels):

        self.predict_fn = predict_fn
        self.labels = list(labels)

        self.holistic_api = mp.solutions.holistic
        self.drawing = mp.solutions.drawing_utils

        self.holistic = self.holistic_api.Holistic(
            static_image_mode=False,
            model_complexity=0,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.lock = threading.Lock()
        self.process_lock = threading.Lock()

        self.buffer = deque(maxlen=SEQUENCE_LENGTH)
        self.hand_recent = deque(maxlen=HAND_MEMORY)

        self.smoother = Smoother(
            n_agree=SMOOTH_AGREE,
            threshold=SMOOTH_THRESHOLD,
            cooldown=SMOOTH_COOLDOWN,
        )

        self.frame_count = 0
        self.last_infer_frame = -1
        self.last_frame_time = time.time()

        self.fps = 0.0
        self.infer_ms = 0.0

        self.current_word = "Waiting..."
        self.confidence = 0.0
        self.top_predictions = []

        self.confirmed_word = "No word confirmed yet"
        self.confirmed_confidence = 0.0

        self.sentence = []

        self.status = "Show your hands"
        self.error = None

        self.closed = False

        self.thread = threading.Thread(
            target=self._inference_loop,
            daemon=True
        )

        self.thread.start()

    def recv(self, frame):

        try:

            if self.closed:
                return frame

            image = frame.to_ndarray(
                format="bgr24"
            )

            if image is None or image.size == 0:
                return frame

            if (
                image.shape[1] != FRAME_WIDTH
                or image.shape[0] != FRAME_HEIGHT
            ):

                image = cv2.resize(
                    image,
                    (FRAME_WIDTH, FRAME_HEIGHT),
                    interpolation=cv2.INTER_AREA
                )

            rgb = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            with self.process_lock:

                if self.closed:
                    return frame

                results = self.holistic.process(rgb)

            feature_vector = extract_from_mediapipe(
                results
            )

            has_hand = (
                results.left_hand_landmarks is not None
                or results.right_hand_landmarks is not None
            )

            now = time.time()

            with self.lock:

                self.buffer.append(
                    np.asarray(
                        feature_vector,
                        dtype=np.float32
                    )
                )

                self.hand_recent.append(has_hand)

                self.frame_count += 1

                dt = now - self.last_frame_time
                self.last_frame_time = now

                if dt > 0:

                    instant_fps = 1.0 / dt

                    self.fps = (
                        instant_fps
                        if self.fps == 0
                        else 0.85 * self.fps
                        + 0.15 * instant_fps
                    )

                status = self.status

            self._draw_landmarks(
                image,
                results
            )

            # Mirror the camera image first.
            image = cv2.flip(image, 1)

            # Draw text after mirroring so it remains readable.
            cv2.putText(
                image,
                status[:42],
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (70, 230, 170),
                1,
                cv2.LINE_AA
            )

            return av.VideoFrame.from_ndarray(
                image,
                format="bgr24"
            )

        except Exception as error:

            with self.lock:

                self.error = (
                    f"{type(error).__name__}: {error}"
                )

                self.status = "Frame processing error"

            return frame

    def _draw_landmarks(self, image, results):

        landmark_sets = [
            (
                results.pose_landmarks,
                self.holistic_api.POSE_CONNECTIONS
            ),
            (
                results.left_hand_landmarks,
                self.holistic_api.HAND_CONNECTIONS
            ),
            (
                results.right_hand_landmarks,
                self.holistic_api.HAND_CONNECTIONS
            )
        ]

        for landmarks, connections in landmark_sets:

            if landmarks:

                self.drawing.draw_landmarks(
                    image,
                    landmarks,
                    connections
                )

    def _inference_loop(self):

        while not self.closed:

            try:

                self._infer_once()

            except Exception as error:

                with self.lock:

                    self.error = (
                        f"{type(error).__name__}: {error}"
                    )

                    self.status = "Prediction error"

            time.sleep(INFER_INTERVAL)

    def _infer_once(self):

        with self.lock:

            active = any(self.hand_recent)

            buffer_size = len(self.buffer)
            frame_id = self.frame_count

            sample = (
                np.asarray(
                    self.buffer,
                    dtype=np.float32
                ).copy()
                if active and buffer_size == SEQUENCE_LENGTH
                else None
            )

        if not active:

            self.smoother.reset()

            with self.lock:

                self.current_word = "Waiting..."
                self.confidence = 0.0
                self.top_predictions = []

                self.status = "Show your hands"

            return

        if sample is None:

            with self.lock:

                self.status = (
                    f"Collecting frames: "
                    f"{buffer_size}/{SEQUENCE_LENGTH}"
                )

            return

        if frame_id == self.last_infer_frame:
            return

        self.last_infer_frame = frame_id

        started = time.time()

        processed = preprocess_sample(sample)

        batch = np.asarray(
            processed,
            dtype=np.float32
        )[None, ...]

        probabilities = self.predict_fn(batch)

        elapsed = (
            time.time() - started
        ) * 1000.0

        top_indices = np.argsort(
            probabilities
        )[-3:][::-1]

        best_index = int(top_indices[0])

        word = self.labels[best_index]

        confidence = float(
            probabilities[best_index]
        )

        accepted = self.smoother.update(
            word,
            confidence
        )

        top_predictions = [
            (
                self.labels[int(index)],
                float(probabilities[index])
            )
            for index in top_indices
        ]

        with self.lock:

            self.infer_ms = elapsed

            self.current_word = word
            self.confidence = confidence

            self.top_predictions = top_predictions

            self.status = "Prediction ready"
            self.error = None

            if accepted is not None:

                self.confirmed_word = accepted
                self.confirmed_confidence = confidence

                self.sentence.append(accepted)

    def get_data(self):

        with self.lock:

            return {
                "word": self.current_word,
                "confidence": self.confidence,
                "top_predictions": list(
                    self.top_predictions
                ),
                "confirmed_word": self.confirmed_word,
                "confirmed_confidence": self.confirmed_confidence,
                "sentence": list(self.sentence),
                "status": self.status,
                "buffer_size": len(self.buffer),
                "error": self.error,
                "fps": self.fps,
                "infer_ms": self.infer_ms
            }

    def reset_sentence(self):

        with self.lock:

            self.sentence.clear()

            self.confirmed_word = "No word confirmed yet"
            self.confirmed_confidence = 0.0

    def delete_last(self):

        with self.lock:

            if self.sentence:
                self.sentence.pop()

    def on_ended(self):

        self.closed = True

        try:

            with self.process_lock:
                self.holistic.close()

        except Exception as error:

            with self.lock:

                self.error = (
                    f"Camera cleanup error: {error}"
                )


def create_processor():

    return SignSenseProcessor(
        predict_function,
        config.WORDS
    )


@st.fragment(run_every=0.5)
def render_results(ctx):

    processor = ctx.video_processor

    if processor is None:

        st.info(
            "Camera is not started. Press START."
        )

        return

    data = processor.get_data()

    st.markdown(
        f"""
        <div class="ss-panel">
            <div class="ss-muted">CURRENT PREDICTION</div>
            <div class="ss-word">
                {html.escape(str(data["word"]))}
            </div>
            <div>
                {data["confidence"] * 100:.1f}% confidence
            </div>
        </div>

        <div class="ss-panel">
            <div class="ss-muted">LAST CONFIRMED WORD</div>
            <div class="ss-confirmed">
                {html.escape(str(data["confirmed_word"]))}
            </div>
            <div>
                {data["confirmed_confidence"] * 100:.1f}% confidence
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("**Top 3 predictions**")

    if data["top_predictions"]:

        for word, confidence in data["top_predictions"]:

            st.write(
                f"**{word}** · {confidence * 100:.1f}%"
            )

            st.progress(
                max(0.0, min(1.0, confidence))
            )

    else:

        st.caption(
            f'Waiting for predictions. Frames collected: '
            f'{data["buffer_size"]}/{SEQUENCE_LENGTH}. '
            "Keep your hands visible."
        )

    first, second, third = st.columns(3)

    first.metric(
        "Frames",
        f'{data["buffer_size"]}/{SEQUENCE_LENGTH}'
    )

    second.metric(
        "Video FPS",
        f'{data["fps"]:.1f}'
    )

    third.metric(
        "Predict ms",
        f'{data["infer_ms"]:.0f}'
    )

    st.info(data["status"])

    if data["error"]:
        st.error(data["error"])


@st.fragment(run_every=0.5)
def render_sentence(ctx):

    processor = ctx.video_processor

    words = (
        processor.get_data()["sentence"]
        if processor is not None
        else []
    )

    sentence = (
        " ".join(words)
        if words
        else "Your recognized sentence will appear here."
    )

    st.markdown(
        f'<div class="ss-sentence">'
        f'{html.escape(sentence)}</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"{len(words)} word(s)"
    )


st.markdown(
    """
    <h1>🤟 SignSense</h1>
    <p class="ss-muted">
        American Sign Language · Live Recognition
    </p>
    """,
    unsafe_allow_html=True
)

st.write(
    "Show your hands clearly and hold each sign steadily "
    "for recognition."
)

st.divider()


try:

    with st.spinner(
        "Loading the five 1D-CNN models..."
    ):

        predict_function = load_ensemble()

except Exception as error:

    st.error(
        f"Could not load the models: {error}"
    )

    st.stop()


camera_column, results_column = st.columns(
    [1.4, 1],
    gap="large"
)


with camera_column:

    st.subheader("Live camera")

    ctx = webrtc_streamer(
        key="signsense-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=create_processor,
        rtc_configuration=None,
        media_stream_constraints={
            "video": {
                "width": {"ideal": FRAME_WIDTH},
                "height": {"ideal": FRAME_HEIGHT},
                "frameRate": {"ideal": FRAME_RATE}
            },
            "audio": False
        },
        async_processing=True
    )

    st.caption(
        "Allow camera access, then press START. "
        "Use only one app at a time with the camera."
    )


with results_column:

    st.subheader("Recognition result")

    render_results(ctx)


st.divider()

st.subheader("Your sentence")


if ctx.video_processor is not None:

    undo_col, clear_col = st.columns(2)

    if undo_col.button(
        "⌫ Delete last word",
        use_container_width=True
    ):

        ctx.video_processor.delete_last()

    if clear_col.button(
        "✕ Clear sentence",
        use_container_width=True
    ):

        ctx.video_processor.reset_sentence()


render_sentence(ctx)


with st.expander("About this prototype"):

    st.write(
        "SignSense uses MediaPipe Holistic and a five-model "
        "1D-CNN ensemble for ASL sign recognition."
    )

    st.metric(
        "Vocabulary",
        len(config.WORDS)
    )

    st.metric(
        "Sequence length",
        SEQUENCE_LENGTH
    )

    st.metric(
        "Features per frame",
        FEATURES_PER_FRAME
    )


