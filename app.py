
from pathlib import Path
from collections import deque
import json
import base64

import cv2
import joblib
import mediapipe as mp
import numpy as np

from flask import Flask, jsonify, render_template, request
from tensorflow.keras.models import load_model

from src.utils.speech_to_text import SpeechToText


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

ANN_MODEL_PATH = BASE_DIR / "models" / "isl_alphabet_model.keras"
SCALER_PATH = BASE_DIR / "models" / "alphabet_scaler.pkl"
ANN_LABELS_PATH = BASE_DIR / "models" / "alphabet_labels.json"

DYNAMIC_MODEL_PATH = BASE_DIR / "models" / "dynamic" / "isl_dynamic_model.keras"
DYNAMIC_LABELS_PATH = BASE_DIR / "models" / "dynamic" / "dynamic_labels.npy"

PHRASE_MODEL_PATH = BASE_DIR / "models" / "phrases" / "isl_phrase_model.keras"
PHRASE_LABELS_PATH = BASE_DIR / "models" / "phrases" / "phrase_labels.json"


# ==================================================
# FLASK
# ==================================================

app = Flask(__name__)
speech_to_text = SpeechToText()


# ==================================================
# LOAD ANN ALPHABET MODEL
# ==================================================

print("Loading ANN alphabet model...")

ann_model = load_model(ANN_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(ANN_LABELS_PATH, "r") as file:
    ann_labels = json.load(file)

print("ANN alphabet model loaded!")


# ==================================================
# LOAD DYNAMIC LSTM MODEL
# ==================================================

print("Loading dynamic sign model...")

dynamic_model = load_model(DYNAMIC_MODEL_PATH)

dynamic_labels = np.load(
    DYNAMIC_LABELS_PATH,
    allow_pickle=True
).tolist()

print("Dynamic sign model loaded!")
print("Dynamic classes:", dynamic_labels)


# ==================================================
# LOAD PHRASE LSTM MODEL
# ==================================================

print("Loading phrase recognition model...")

phrase_model = load_model(PHRASE_MODEL_PATH)

with open(PHRASE_LABELS_PATH, "r") as file:
    phrase_labels = json.load(file)

print("Phrase model loaded!")
print("Phrase classes:", phrase_labels)


# ==================================================
# MEDIAPIPE HANDS - ANN AND DYNAMIC MODEL
# ==================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.7
)


# ==================================================
# MEDIAPIPE HOLISTIC - PHRASE MODEL
# ==================================================

mp_holistic = mp.solutions.holistic

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    refine_face_landmarks=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


# ==================================================
# SEQUENCE SETTINGS
# ==================================================

SEQUENCE_LENGTH = 30

DYNAMIC_FEATURES = 63
PHRASE_FEATURES = 258

dynamic_sequence = deque(maxlen=SEQUENCE_LENGTH)
phrase_sequence = deque(maxlen=SEQUENCE_LENGTH)


# ==================================================
# ANN FEATURE EXTRACTION
# ==================================================

def extract_landmarks(hand):

    wrist = hand.landmark[0]

    landmarks = []

    for point in hand.landmark:

        landmarks.extend([
            point.x - wrist.x,
            point.y - wrist.y,
            point.z - wrist.z
        ])

    normalized = np.array(
        landmarks,
        dtype=np.float32
    )

    scale = max(
        np.max(np.abs(normalized)),
        1e-6
    )

    normalized = normalized / scale

    return normalized


# ==================================================
# PHRASE FEATURE EXTRACTION
# MUST MATCH COLLECTOR EXACTLY
# ==================================================

def extract_phrase_features(results):

    features = []

    # Pose: 33 landmarks x 4 values = 132

    if results.pose_landmarks:

        for point in results.pose_landmarks.landmark:

            features.extend([
                point.x,
                point.y,
                point.z,
                point.visibility
            ])

    else:

        features.extend([0.0] * 132)

    # Left hand: 21 landmarks x 3 values = 63

    if results.left_hand_landmarks:

        for point in results.left_hand_landmarks.landmark:

            features.extend([
                point.x,
                point.y,
                point.z
            ])

    else:

        features.extend([0.0] * 63)

    # Right hand: 21 landmarks x 3 values = 63

    if results.right_hand_landmarks:

        for point in results.right_hand_landmarks.landmark:

            features.extend([
                point.x,
                point.y,
                point.z
            ])

    else:

        features.extend([0.0] * 63)

    return np.array(
        features,
        dtype=np.float32
    )


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/")
def dashboard():

    return render_template("dashboard.html")


# ==================================================
# LIVE TRANSLATOR
# ==================================================

@app.route("/live-translator")
def live_translator():

    return render_template("live_translator.html")


# ==================================================
# SPEECH TO TEXT
# ==================================================

@app.route("/api/speech-to-text", methods=["POST"])
def speech_to_text_api():

    try:

        print("Starting speech recognition...")

        recognized_text = speech_to_text.listen()

        if not recognized_text:

            return jsonify({
                "success": False,
                "error": "No speech recognized. Please try again."
            })

        return jsonify({
            "success": True,
            "text": recognized_text
        })

    except Exception as error:

        print("Speech recognition error:", error)

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# ==================================================
# RESET ALL SEQUENCES
# ==================================================

@app.route("/api/reset-sequence", methods=["POST"])
def reset_sequence():

    dynamic_sequence.clear()
    phrase_sequence.clear()

    return jsonify({
        "status": "success",
        "message": "All recognition sequences reset"
    })


# ==================================================
# UNIFIED AI PREDICTION
# ANN + DYNAMIC LSTM + PHRASE LSTM
# ==================================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        if not data or "image" not in data:

            return jsonify({
                "error": "Image is missing"
            }), 400

        # ------------------------------------------
        # DECODE IMAGE
        # ------------------------------------------

        image_data = data["image"].split(",", 1)[1]

        image_bytes = base64.b64decode(image_data)

        image_array = np.frombuffer(
            image_bytes,
            np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return jsonify({
                "error": "Invalid image"
            }), 400

        # ------------------------------------------
        # PHRASE MODEL: MEDIAPIPE HOLISTIC
        # ------------------------------------------

        # The collector flips the frame before
        # extracting Holistic landmarks.
        phrase_frame = cv2.flip(frame, 1)

        phrase_rgb = cv2.cvtColor(
            phrase_frame,
            cv2.COLOR_BGR2RGB
        )

        holistic_results = holistic.process(phrase_rgb)

        phrase_has_landmarks = (
            holistic_results.pose_landmarks is not None
            or holistic_results.left_hand_landmarks is not None
            or holistic_results.right_hand_landmarks is not None
        )

        phrase_prediction = "Waiting for sign..."
        phrase_confidence = 0.0
        phrase_frames = 0

        if phrase_has_landmarks:

            phrase_features = extract_phrase_features(
                holistic_results
            )

            phrase_sequence.append(phrase_features)

            phrase_frames = len(phrase_sequence)

            if phrase_frames == SEQUENCE_LENGTH:

                phrase_input = np.array(
                    phrase_sequence,
                    dtype=np.float32
                ).reshape(
                    1,
                    SEQUENCE_LENGTH,
                    PHRASE_FEATURES
                )

                phrase_probabilities = phrase_model.predict(
                    phrase_input,
                    verbose=0
                )[0]

                phrase_index = int(
                    np.argmax(phrase_probabilities)
                )

                phrase_prediction = str(
                    phrase_labels[phrase_index]
                )

                phrase_confidence = float(
                    phrase_probabilities[phrase_index] * 100
                )

        else:

            phrase_sequence.clear()
            phrase_frames = 0

            phrase_prediction = "No phrase detected"

        # ------------------------------------------
        # ANN + DYNAMIC MODEL: MEDIAPIPE HANDS
        # ------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        hand_results = hands.process(rgb)

        if not hand_results.multi_hand_landmarks:

            dynamic_sequence.clear()

            return jsonify({

                "hand_detected": False,

                "prediction": "No hand detected",
                "confidence": 0,

                "static_prediction": "No hand detected",
                "static_confidence": 0,

                "dynamic_prediction": "Waiting for hand",
                "dynamic_confidence": 0,
                "sequence_frames": 0,

                "phrase_prediction": phrase_prediction,
                "phrase_confidence": round(
                    phrase_confidence, 1
                ),
                "phrase_frames": phrase_frames

            })

        hand = hand_results.multi_hand_landmarks[0]

        features = extract_landmarks(hand)

        # ------------------------------------------
        # ANN: ALPHABET PREDICTION
        # ------------------------------------------

        ann_input = features.reshape(
            1,
            DYNAMIC_FEATURES
        )

        ann_scaled = scaler.transform(ann_input)

        ann_probabilities = ann_model.predict(
            ann_scaled,
            verbose=0
        )[0]

        ann_index = int(
            np.argmax(ann_probabilities)
        )

        static_prediction = str(
            ann_labels[ann_index]
        )

        static_confidence = float(
            ann_probabilities[ann_index] * 100
        )

        # ------------------------------------------
        # LSTM: DYNAMIC SIGN PREDICTION
        # ------------------------------------------

        dynamic_sequence.append(features)

        dynamic_prediction = "Collecting frames..."
        dynamic_confidence = 0.0

        if len(dynamic_sequence) == SEQUENCE_LENGTH:

            dynamic_input = np.array(
                dynamic_sequence,
                dtype=np.float32
            ).reshape(
                1,
                SEQUENCE_LENGTH,
                DYNAMIC_FEATURES
            )

            dynamic_probabilities = dynamic_model.predict(
                dynamic_input,
                verbose=0
            )[0]

            dynamic_index = int(
                np.argmax(dynamic_probabilities)
            )

            dynamic_prediction = str(
                dynamic_labels[dynamic_index]
            )

            dynamic_confidence = float(
                dynamic_probabilities[dynamic_index] * 100
            )

        # ------------------------------------------
        # FINAL RESPONSE
        # ------------------------------------------

        return jsonify({

            "hand_detected": True,

            # ANN
            "prediction": static_prediction,
            "confidence": round(
                static_confidence, 1
            ),

            "static_prediction": static_prediction,
            "static_confidence": round(
                static_confidence, 1
            ),

            # Dynamic LSTM
            "dynamic_prediction": dynamic_prediction,
            "dynamic_confidence": round(
                dynamic_confidence, 1
            ),
            "sequence_frames": len(dynamic_sequence),

            # Phrase LSTM
            "phrase_prediction": phrase_prediction,
            "phrase_confidence": round(
                phrase_confidence, 1
            ),
            "phrase_frames": phrase_frames

        })

    except Exception as error:

        print("Prediction error:", error)

        return jsonify({
            "error": str(error)
        }), 500


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
