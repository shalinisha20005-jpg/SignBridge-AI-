
import cv2
import json
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st

from pathlib import Path
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "isl_alphabet_model.keras"
SCALER_PATH = BASE_DIR / "models" / "alphabet_scaler.pkl"
LABELS_PATH = BASE_DIR / "models" / "alphabet_labels.json"


@st.cache_resource
def load_model():
    from tensorflow.keras.models import load_model

    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    with open(LABELS_PATH, "r") as file:
        labels = json.load(file)

    return model, scaler, labels


class SignRecognitionProcessor(VideoProcessorBase):

    def __init__(self):
        self.model, self.scaler, self.labels = load_model()

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.prediction = "Waiting..."
        self.confidence = 0.0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            self.mp_draw.draw_landmarks(
                image,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )

            landmarks = []

            wrist_x = hand_landmarks.landmark[0].x
            wrist_y = hand_landmarks.landmark[0].y
            wrist_z = hand_landmarks.landmark[0].z

            for landmark in hand_landmarks.landmark:

                landmarks.extend([
                    landmark.x - wrist_x,
                    landmark.y - wrist_y,
                    landmark.z - wrist_z
                ])

            input_data = np.array(landmarks).reshape(1, -1)

            scaled_data = self.scaler.transform(input_data)

            probabilities = self.model.predict(
                scaled_data,
                verbose=0
            )

            predicted_index = int(np.argmax(probabilities))
            self.confidence = float(
                np.max(probabilities) * 100
            )

            self.prediction = str(
                self.labels[predicted_index]
            )

            cv2.putText(
                image,
                f"Sign: {self.prediction}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (180, 100, 255),
                3
            )

            cv2.putText(
                image,
                f"Confidence: {self.confidence:.1f}%",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        else:
            self.prediction = "No hand detected"
            self.confidence = 0.0

            cv2.putText(
                image,
                "Show your hand",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 165, 255),
                2
            )

        return frame.from_ndarray(
            image,
            format="bgr24"
        )

    def __del__(self):
        if hasattr(self, "hands"):
            self.hands.close()


def show_live_translator():

    st.subheader("Real-Time ISL Alphabet Recognition")

    st.write(
        "Show your hand gestures to the camera. "
        "The trained AI model will predict the alphabet."
    )

    st.info(
        "Allow camera access when your browser requests permission."
    )

    webrtc_streamer(
        key="signbridge-live",
        video_processor_factory=SignRecognitionProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )
