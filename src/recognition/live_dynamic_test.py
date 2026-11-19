
import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model

# Model paths
MODEL_PATH = "models/dynamic/isl_dynamic_model.keras"
LABEL_PATH = "models/dynamic/dynamic_labels.npy"

# Configuration
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.75

# Load trained LSTM model
print("Loading LSTM model...")

model = load_model(MODEL_PATH)
labels = np.load(LABEL_PATH, allow_pickle=True)

print("Model loaded!")
print("Classes:", labels)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Store recent 30 frames
sequence = deque(maxlen=SEQUENCE_LENGTH)

# Webcam
camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Camera could not be opened.")
    hands.close()
    raise SystemExit

print("\nSIGNBRIDGE AI - LIVE DYNAMIC RECOGNITION")
print("----------------------------------------")
print("Perform J or Z movement.")
print("Press Q to quit.")

prediction_text = "Waiting..."
confidence = 0.0

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame error.")
            break

        # Match dataset collection
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            # Wrist-relative normalization
            wrist = hand.landmark[0]
            landmarks = []

            for point in hand.landmark:
                landmarks.extend([
                    point.x - wrist.x,
                    point.y - wrist.y,
                    point.z - wrist.z
                ])

            landmarks = np.array(
                landmarks,
                dtype=np.float32
            )

            # Same scale normalization as training data
            scale = max(
                np.max(np.abs(landmarks)),
                1e-6
            )

            landmarks = landmarks / scale

            sequence.append(landmarks)

            # Predict after collecting 30 frames
            if len(sequence) == SEQUENCE_LENGTH:

                input_data = np.array(
                    sequence,
                    dtype=np.float32
                ).reshape(
                    1,
                    SEQUENCE_LENGTH,
                    63
                )

                probabilities = model.predict(
                    input_data,
                    verbose=0
                )[0]

                index = int(np.argmax(probabilities))

                confidence = float(
                    probabilities[index]
                )

                if confidence >= CONFIDENCE_THRESHOLD:
                    prediction_text = str(labels[index])
                else:
                    prediction_text = "Uncertain"

        else:
            sequence.clear()
            prediction_text = "No hand detected"
            confidence = 0.0

        # Display prediction
        cv2.putText(
            frame,
            f"Prediction: {prediction_text}",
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
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Perform J or Z | Q: Quit",
            (20, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "SignBridge AI - LSTM Recognition",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()

print("\nLive recognition stopped.")
