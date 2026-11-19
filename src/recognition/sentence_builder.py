
import cv2
import json
import joblib
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time
from src.utils.speech import SpeechEngine

# Load trained model
model = tf.keras.models.load_model(
    "models/isl_alphabet_model.keras"
)

scaler = joblib.load("models/alphabet_scaler.pkl")

with open("models/alphabet_labels.json") as file:
    labels = json.load(file)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

sentence = ""
speaker = SpeechEngine()
last_letter = ""
last_capture_time = 0

print("SIGNBRIDGE AI - SENTENCE BUILDER")
print("A: Add predicted letter")
print("S: Add space")
print("B: Backspace")
print("C: Clear sentence")
print("Q: Quit")

try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        prediction = "Show your hand"
        confidence = 0.0

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            coords = []

            for point in hand.landmark:
                coords.extend([point.x, point.y, point.z])

            wrist = coords[:3]
            normalized = []

            for i in range(0, len(coords), 3):
                normalized.extend([
                    coords[i] - wrist[0],
                    coords[i + 1] - wrist[1],
                    coords[i + 2] - wrist[2]
                ])

            scale = max(
                max(abs(v) for v in normalized),
                1e-6
            )

            normalized = [v / scale for v in normalized]

            features = np.array(
                normalized, dtype=np.float32
            ).reshape(1, -1)

            features = scaler.transform(features)

            probabilities = model.predict(
                features, verbose=0
            )[0]

            index = np.argmax(probabilities)

            prediction = labels[index]
            confidence = float(probabilities[index])

        cv2.putText(
            frame,
            f"Prediction: {prediction}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}%",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        display_sentence = sentence[-35:]

        cv2.putText(
            frame,
            f"Sentence: {display_sentence}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "A:Add | S:Space | B:Delete | C:Clear | Q:Quit",
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow("SignBridge AI - Sentence Builder", frame)

        key = cv2.waitKey(1) & 0xFF

        current_time = time.time()

        if key == ord("a"):
            if (
                prediction in labels
                and confidence >= 0.80
                and current_time - last_capture_time >= 1.0
            ):
                sentence += prediction
                last_letter = prediction
                last_capture_time = current_time
                print("Sentence:", sentence)

        elif key == ord("s"):
            if sentence and not sentence.endswith(" "):
                sentence += " "
                print("Sentence:", sentence)

        elif key == ord("b"):
            sentence = sentence[:-1]
            print("Sentence:", sentence)

        elif key == ord("c"):
            sentence = ""
            print("Sentence cleared.")
        elif key == ord("p"):
            if sentence.strip():
              print("Speaking:", sentence)
              speaker.speak(sentence)

        elif key == ord("q"):
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
    speaker.stop()

print("Final sentence:", sentence)
