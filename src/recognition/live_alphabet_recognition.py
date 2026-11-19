
import cv2
import json
import joblib
import numpy as np
import mediapipe as mp
import tensorflow as tf

# Load trained model and preprocessing files
model = tf.keras.models.load_model(
    "models/isl_alphabet_model.keras"
)

scaler = joblib.load(
    "models/alphabet_scaler.pkl"
)

with open("models/alphabet_labels.json", "r") as file:
    labels = json.load(file)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Camera could not be opened.")
    hands.close()
    exit()

print("SignBridge AI - Live Alphabet Recognition")
print("Press Q to quit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        prediction_text = "Show your hand"
        confidence = 0.0

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            coordinates = []

            for point in hand_landmarks.landmark:
                coordinates.extend([
                    point.x,
                    point.y,
                    point.z
                ])

            # Match the training normalization
            wrist = coordinates[:3]

            normalized = []

            for i in range(0, len(coordinates), 3):
                normalized.extend([
                    coordinates[i] - wrist[0],
                    coordinates[i + 1] - wrist[1],
                    coordinates[i + 2] - wrist[2]
                ])

            scale = max(
                max(abs(v) for v in normalized),
                1e-6
            )

            normalized = [
                v / scale for v in normalized
            ]

            features = np.array(
                normalized, dtype=np.float32
            ).reshape(1, -1)

            features = scaler.transform(features)

            probabilities = model.predict(
                features, verbose=0
            )[0]

            predicted_index = np.argmax(probabilities)

            prediction_text = labels[predicted_index]
            confidence = float(probabilities[predicted_index])

        cv2.rectangle(
            frame, (10, 10), (350, 110),
            (30, 30, 30), -1
        )

        cv2.putText(
            frame,
            f"Letter: {prediction_text}",
            (25, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}%",
            (25, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "SignBridge AI - Live Recognition", frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()
