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

DYNAMIC_MODEL_PATH = (
    BASE_DIR / "models" / "dynamic" / "isl_dynamic_model.keras"
)

DYNAMIC_LABELS_PATH = (
    BASE_DIR / "models" / "dynamic" / "dynamic_labels.npy"
)

PHRASE_MODEL_PATH = (
    BASE_DIR / "models" / "phrases" / "isl_phrase_model.keras"
)

PHRASE_LABELS_PATH = (
    BASE_DIR / "models" / "phrases" / "phrase_labels.json"
)


# ==================================================
# FLASK APPLICATION
# ==================================================

app = Flask(__name__)

speech_to_text = SpeechToText()


# ==================================================
# MODEL SETTINGS
# ==================================================

SEQUENCE_LENGTH = 30

DYNAMIC_FEATURES = 63
PHRASE_FEATURES = 258


# ==================================================
# LOAD ALPHABET ANN MODEL
# ==================================================

print("\nLoading Alphabet ANN model...")

ann_model = load_model(ANN_MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

with open(ANN_LABELS_PATH, "r") as file:
    ann_labels = json.load(file)

print("Alphabet ANN loaded!")
print("Alphabet classes:", ann_labels)


# ==================================================
# LOAD DYNAMIC LSTM MODEL
# ==================================================

print("\nLoading Dynamic LSTM model...")

dynamic_model = load_model(DYNAMIC_MODEL_PATH)

dynamic_labels = np.load(
    DYNAMIC_LABELS_PATH,
    allow_pickle=True
).tolist()

print("Dynamic LSTM loaded!")
print("Dynamic classes:", dynamic_labels)


# ==================================================
# LOAD PHRASE LSTM MODEL
# ==================================================

print("\nLoading Phrase LSTM model...")

phrase_model = load_model(PHRASE_MODEL_PATH)

with open(PHRASE_LABELS_PATH, "r") as file:
    phrase_labels = json.load(file)

print("Phrase LSTM loaded!")
print("Phrase classes:", phrase_labels)


# ==================================================
# MEDIAPIPE HANDS
# ALPHABET + DYNAMIC
# ==================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# ==================================================
# MEDIAPIPE HOLISTIC
# PHRASE RECOGNITION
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
# SEQUENCE BUFFERS
# ==================================================

dynamic_sequence = deque(maxlen=SEQUENCE_LENGTH)

phrase_sequence = deque(maxlen=SEQUENCE_LENGTH)


# ==================================================
# IMAGE DECODING
# ==================================================

def decode_image(data):

    if not data or "image" not in data:
        raise ValueError("Image is missing")

    image_data = data["image"]

    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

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
        raise ValueError("Invalid image")

    return frame


# ==================================================
# ALPHABET / DYNAMIC LANDMARK EXTRACTION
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
# MUST MATCH TRAINING DATA
# ==================================================

def extract_phrase_features(results):

    features = []

    # ----------------------------------------------
    # POSE
    # 33 landmarks x 4 = 132 features
    # ----------------------------------------------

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


    # ----------------------------------------------
    # LEFT HAND
    # 21 landmarks x 3 = 63 features
    # ----------------------------------------------

    if results.left_hand_landmarks:

        for point in results.left_hand_landmarks.landmark:

            features.extend([
                point.x,
                point.y,
                point.z
            ])

    else:

        features.extend([0.0] * 63)


    # ----------------------------------------------
    # RIGHT HAND
    # 21 landmarks x 3 = 63 features
    # ----------------------------------------------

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
# ALPHABET PREDICTION HELPER
# ==================================================

def predict_alphabet_from_hand(hand):

    features = extract_landmarks(hand)

    ann_input = features.reshape(
        1,
        DYNAMIC_FEATURES
    )

    ann_scaled = scaler.transform(ann_input)

    probabilities = ann_model.predict(
        ann_scaled,
        verbose=0
    )[0]

    prediction_index = int(
        np.argmax(probabilities)
    )

    prediction = str(
        ann_labels[prediction_index]
    )

    confidence = float(
        probabilities[prediction_index] * 100
    )

    return prediction, confidence


# ==================================================
# DYNAMIC PREDICTION HELPER
# ==================================================

def predict_dynamic_sequence():

    if len(dynamic_sequence) < SEQUENCE_LENGTH:

        return "Collecting frames...", 0.0

    dynamic_input = np.array(
        dynamic_sequence,
        dtype=np.float32
    ).reshape(
        1,
        SEQUENCE_LENGTH,
        DYNAMIC_FEATURES
    )

    probabilities = dynamic_model.predict(
        dynamic_input,
        verbose=0
    )[0]

    prediction_index = int(
        np.argmax(probabilities)
    )

    prediction = str(
        dynamic_labels[prediction_index]
    )

    confidence = float(
        probabilities[prediction_index] * 100
    )

    return prediction, confidence


# ==================================================
# PHRASE PREDICTION HELPER
# ==================================================

def predict_phrase_sequence():

    if len(phrase_sequence) < SEQUENCE_LENGTH:

        return "Collecting frames...", 0.0

    phrase_input = np.array(
        phrase_sequence,
        dtype=np.float32
    ).reshape(
        1,
        SEQUENCE_LENGTH,
        PHRASE_FEATURES
    )

    probabilities = phrase_model.predict(
        phrase_input,
        verbose=0
    )[0]

    prediction_index = int(
        np.argmax(probabilities)
    )

    prediction = str(
        phrase_labels[prediction_index]
    )

    confidence = float(
        probabilities[prediction_index] * 100
    )

    return prediction, confidence


# ==================================================
# DASHBOARD
# ==================================================

@app.route("/")
def dashboard():

    return render_template("dashboard.html")


# ==================================================
# RECOGNITION PAGES
# ==================================================

@app.route("/live-translator")
def live_translator():

    return render_template("live_translator.html")


@app.route("/alphabet-recognition")
def alphabet_recognition():

    return render_template("alphabet_recognition.html")


@app.route("/dynamic-recognition")
def dynamic_recognition():

    return render_template("dynamic_recognition.html")


@app.route("/phrase-recognition")
def phrase_recognition():

    return render_template("phrase_recognition.html")


@app.route("/sentence-builder")
def sentence_builder():

    return render_template("sentence_builder.html")

@app.route("/learning-assistant")
def learning_assistant():
    return render_template("learning_assistant.html")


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
        "message": "All sequences reset"
    })


# ==================================================
# ALPHABET RECOGNITION API
# ANN ONLY
# ==================================================

@app.route("/api/predict-alphabet", methods=["POST"])
def predict_alphabet():

    try:

        data = request.get_json()

        frame = decode_image(data)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        hand_results = hands.process(rgb)

        if not hand_results.multi_hand_landmarks:

            return jsonify({
                "hand_detected": False,
                "prediction": "No hand detected",
                "confidence": 0
            })

        hand = hand_results.multi_hand_landmarks[0]

        prediction, confidence = predict_alphabet_from_hand(
            hand
        )

        return jsonify({

            "hand_detected": True,

            "prediction": prediction,

            "confidence": round(
                confidence,
                2
            )

        })

    except Exception as error:

        print("Alphabet prediction error:", error)

        return jsonify({
            "error": str(error)
        }), 500


# ==================================================
# DYNAMIC RECOGNITION API
# DYNAMIC LSTM ONLY
# ==================================================

@app.route("/api/predict-dynamic", methods=["POST"])
def predict_dynamic():

    try:

        data = request.get_json()

        frame = decode_image(data)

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

                "sequence_frames": 0

            })

        hand = hand_results.multi_hand_landmarks[0]

        features = extract_landmarks(hand)

        dynamic_sequence.append(features)

        prediction, confidence = predict_dynamic_sequence()

        return jsonify({

            "hand_detected": True,

            "prediction": prediction,

            "confidence": round(
                confidence,
                2
            ),

            "sequence_frames": len(dynamic_sequence)

        })

    except Exception as error:

        print("Dynamic prediction error:", error)

        return jsonify({
            "error": str(error)
        }), 500


# ==================================================
# RESET DYNAMIC SEQUENCE
# ==================================================

@app.route("/api/reset-dynamic", methods=["POST"])
def reset_dynamic():

    dynamic_sequence.clear()

    return jsonify({
        "status": "success",
        "message": "Dynamic sequence reset"
    })


# ==================================================
# PHRASE RECOGNITION API
# PHRASE LSTM ONLY
# ==================================================

@app.route("/api/predict-phrase", methods=["POST"])
def predict_phrase():

    try:

        data = request.get_json()

        frame = decode_image(data)

        # Mirror image to match training preprocessing
        phrase_frame = cv2.flip(frame, 1)

        phrase_rgb = cv2.cvtColor(
            phrase_frame,
            cv2.COLOR_BGR2RGB
        )

        holistic_results = holistic.process(
            phrase_rgb
        )

        phrase_has_landmarks = (

            holistic_results.pose_landmarks is not None

            or holistic_results.left_hand_landmarks is not None

            or holistic_results.right_hand_landmarks is not None

        )

        if not phrase_has_landmarks:

            phrase_sequence.clear()

            return jsonify({

                "hand_detected": False,

                "prediction": "No sign detected",

                "confidence": 0,

                "sequence_frames": 0

            })

        phrase_features = extract_phrase_features(
            holistic_results
        )

        phrase_sequence.append(
            phrase_features
        )

        prediction, confidence = predict_phrase_sequence()

        return jsonify({

            "hand_detected": True,

            "prediction": prediction,

            "confidence": round(
                confidence,
                2
            ),

            "sequence_frames": len(phrase_sequence)

        })

    except Exception as error:

        print("Phrase prediction error:", error)

        return jsonify({
            "error": str(error)
        }), 500


# ==================================================
# RESET PHRASE SEQUENCE
# ==================================================

@app.route("/api/reset-phrase", methods=["POST"])
def reset_phrase():

    phrase_sequence.clear()

    return jsonify({
        "status": "success",
        "message": "Phrase sequence reset"
    })


# ==================================================
# UNIFIED LIVE SIGN TRANSLATOR
# ANN + DYNAMIC LSTM + PHRASE LSTM
# ==================================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        frame = decode_image(data)

        # ==========================================
        # PHRASE RECOGNITION
        # ==========================================

        phrase_frame = cv2.flip(
            frame,
            1
        )

        phrase_rgb = cv2.cvtColor(
            phrase_frame,
            cv2.COLOR_BGR2RGB
        )

        holistic_results = holistic.process(
            phrase_rgb
        )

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

            phrase_sequence.append(
                phrase_features
            )

            phrase_frames = len(phrase_sequence)

            phrase_prediction, phrase_confidence = (
                predict_phrase_sequence()
            )

        else:

            phrase_sequence.clear()

            phrase_prediction = "No phrase detected"

            phrase_frames = 0


        # ==========================================
        # ALPHABET + DYNAMIC RECOGNITION
        # ==========================================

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
                    phrase_confidence,
                    1
                ),

                "phrase_frames": phrase_frames

            })

        hand = hand_results.multi_hand_landmarks[0]

        # ==========================================
        # ALPHABET ANN
        # ==========================================

        static_prediction, static_confidence = (
            predict_alphabet_from_hand(hand)
        )

        # ==========================================
        # DYNAMIC LSTM
        # ==========================================

        features = extract_landmarks(hand)

        dynamic_sequence.append(features)

        dynamic_prediction, dynamic_confidence = (
            predict_dynamic_sequence()
        )

        # ==========================================
        # FINAL RESPONSE
        # ==========================================

        return jsonify({

            "hand_detected": True,

            # Alphabet
            "prediction": static_prediction,

            "confidence": round(
                static_confidence,
                1
            ),

            "static_prediction": static_prediction,

            "static_confidence": round(
                static_confidence,
                1
            ),

            # Dynamic
            "dynamic_prediction": dynamic_prediction,

            "dynamic_confidence": round(
                dynamic_confidence,
                1
            ),

            "sequence_frames": len(dynamic_sequence),

            # Phrase
            "phrase_prediction": phrase_prediction,

            "phrase_confidence": round(
                phrase_confidence,
                1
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