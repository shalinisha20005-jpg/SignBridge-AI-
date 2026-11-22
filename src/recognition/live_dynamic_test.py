import cv2
import mediapipe as mp
import numpy as np

from collections import deque
from tensorflow.keras.models import load_model

# ==================================================
# MODEL PATHS
# ==================================================

MODEL_PATH = "models/dynamic/isl_dynamic_model.keras"

LABEL_PATH = "models/dynamic/dynamic_labels.npy"

# ==================================================
# CONFIGURATION
# ==================================================

SEQUENCE_LENGTH = 30

CONFIDENCE_THRESHOLD = 0.75

FEATURES = 63

# ==================================================
# LOAD MODEL
# ==================================================

print("Loading LSTM model...")

model = load_model(MODEL_PATH)

labels = np.load(
    LABEL_PATH,
    allow_pickle=True
)

print("\nModel loaded successfully!")

print("\nRecognized signs:")

for label in labels:
    print("-", label)

# ==================================================
# MEDIAPIPE SETUP
# ==================================================

mp_hands = mp.solutions.hands

mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=1,

    min_detection_confidence=0.7,

    min_tracking_confidence=0.7

)

# ==================================================
# SEQUENCE BUFFER
# ==================================================

sequence = deque(
    maxlen=SEQUENCE_LENGTH
)

# ==================================================
# CAMERA
# ==================================================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():

    print("Camera could not be opened.")

    hands.close()

    raise SystemExit

# ==================================================
# DISPLAY
# ==================================================

print("\n======================================")

print("SIGNBRIDGE AI - LIVE DYNAMIC RECOGNITION")

print("======================================")

print("\nAvailable signs:")

print(", ".join(labels))

print("\nPerform any recognized sign.")

print("Press Q to quit.")

prediction_text = "Waiting..."

confidence = 0.0

# ==================================================
# LIVE RECOGNITION
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Camera frame error.")

            break

        # Mirror camera
        frame = cv2.flip(
            frame,
            1
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        # ==================================================
        # HAND DETECTED
        # ==================================================

        if results.multi_hand_landmarks:

            hand = (
                results.multi_hand_landmarks[0]
            )

            mp_draw.draw_landmarks(

                frame,

                hand,

                mp_hands.HAND_CONNECTIONS

            )

            # ----------------------------------------------
            # EXTRACT LANDMARKS
            # ----------------------------------------------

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

            # ----------------------------------------------
            # NORMALIZATION
            # ----------------------------------------------

            scale = max(

                np.max(
                    np.abs(landmarks)
                ),

                1e-6

            )

            landmarks = landmarks / scale

            # ----------------------------------------------
            # ADD FRAME
            # ----------------------------------------------

            sequence.append(
                landmarks
            )

            # ----------------------------------------------
            # PREDICTION
            # ----------------------------------------------

            if len(sequence) == SEQUENCE_LENGTH:

                input_data = np.array(

                    sequence,

                    dtype=np.float32

                ).reshape(

                    1,

                    SEQUENCE_LENGTH,

                    FEATURES

                )

                probabilities = model.predict(

                    input_data,

                    verbose=0

                )[0]

                index = int(
                    np.argmax(probabilities)
                )

                confidence = float(
                    probabilities[index]
                )

                predicted_sign = str(
                    labels[index]
                )

                if confidence >= CONFIDENCE_THRESHOLD:

                    prediction_text = predicted_sign

                else:

                    prediction_text = "Uncertain"

        # ==================================================
        # NO HAND DETECTED
        # ==================================================

        else:

            sequence.clear()

            prediction_text = "No hand detected"

            confidence = 0.0

        # ==================================================
        # DISPLAY PREDICTION
        # ==================================================

        cv2.putText(

            frame,

            f"Prediction: {prediction_text}",

            (20, 45),

            cv2.FONT_HERSHEY_SIMPLEX,

            1,

            (0, 255, 0),

            2

        )

        # ==================================================
        # DISPLAY CONFIDENCE
        # ==================================================

        cv2.putText(

            frame,

            f"Confidence: {confidence * 100:.1f}%",

            (20, 85),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 255),

            2

        )

        # ==================================================
        # DISPLAY FRAME COUNT
        # ==================================================

        cv2.putText(

            frame,

            f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",

            (20, 125),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (255, 255, 255),

            2

        )

        # ==================================================
        # DISPLAY AVAILABLE SIGNS
        # ==================================================

        cv2.putText(

            frame,

            "Signs: HELLO | THANK_YOU | PLEASE | SORRY | J | Z",

            (20, 165),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.5,

            (255, 255, 255),

            1

        )

        cv2.putText(

            frame,

            "Q: Quit",

            (20, 200),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (255, 255, 255),

            2

        )

        # ==================================================
        # DISPLAY CAMERA
        # ==================================================

        cv2.imshow(

            "SignBridge AI - Dynamic Recognition",

            frame

        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

# ==================================================
# CLEANUP
# ==================================================

finally:

    camera.release()

    hands.close()

    cv2.destroyAllWindows()

print("\nLive recognition stopped.")