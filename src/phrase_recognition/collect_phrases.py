
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
import time

# -----------------------------------------
# PROJECT SETTINGS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "phrases"

PHRASES = [
    "HELLO",
    "GOOD_MORNING",
    "GOOD_AFTERNOON",
    "GOOD_EVENING",
    "HOW_ARE_YOU",
    "WHAT_IS_YOUR_NAME",
    "THANK_YOU",
    "PEACE"
]

SEQUENCE_LENGTH = 30
FEATURES = 258

# -----------------------------------------
# MEDIAPIPE HOLISTIC
# -----------------------------------------

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    refine_face_landmarks=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------------------------
# LANDMARK EXTRACTION
# -----------------------------------------

def extract_features(results):

    features = []

    # Pose: 33 landmarks × 4 values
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

    # Left hand: 21 landmarks × 3 values
    if results.left_hand_landmarks:
        for point in results.left_hand_landmarks.landmark:
            features.extend([
                point.x,
                point.y,
                point.z
            ])
    else:
        features.extend([0.0] * 63)

    # Right hand: 21 landmarks × 3 values
    if results.right_hand_landmarks:
        for point in results.right_hand_landmarks.landmark:
            features.extend([
                point.x,
                point.y,
                point.z
            ])
    else:
        features.extend([0.0] * 63)

    return np.array(features, dtype=np.float32)


# -----------------------------------------
# SELECT PHRASE
# -----------------------------------------

print("\nSIGNBRIDGE AI - PHRASE DATA COLLECTION")

for index, phrase in enumerate(PHRASES, start=1):
    print(f"{index}. {phrase}")

while True:
    try:
        choice = int(input("\nSelect phrase number (1-8): "))

        if 1 <= choice <= len(PHRASES):
            selected_phrase = PHRASES[choice - 1]
            break

        print("Choose a number between 1 and 8.")

    except ValueError:
        print("Enter a valid number.")

SAVE_DIR = DATA_DIR / selected_phrase
SAVE_DIR.mkdir(parents=True, exist_ok=True)

existing_files = list(SAVE_DIR.glob("*.npy"))
sample_number = len(existing_files)

print("\nSelected phrase:", selected_phrase)
print("Existing samples:", sample_number)

# -----------------------------------------
# CAMERA
# -----------------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Could not open MacBook webcam.")

print("Webcam opened successfully!", flush=True)
print("Starting phrase collection window...", flush=True)

print("\nCAMERA INSTRUCTIONS")
print("R = Record one 30-frame sequence")
print("Q = Quit")
print("Perform the complete phrase naturally.")
print("Use a verified ISL reference for the selected phrase.")

# -----------------------------------------
# COLLECTION LOOP
# -----------------------------------------

recording = False
sequence = []

while cap.isOpened():
    print("DEBUG 2: Entered camera loop", flush=True)

    success, frame = cap.read()
    print("DEBUG 3: Frame received =", success, flush=True)

    if not success:
        print("Camera frame unavailable.")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = holistic.process(rgb)

    # Draw pose and both hands
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS
        )

    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS
        )

    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS
        )

    features = extract_features(results)

    if recording:

        sequence.append(features)

        cv2.putText(
            frame,
            f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        if len(sequence) == SEQUENCE_LENGTH:

            sample_path = SAVE_DIR / f"{sample_number}.npy"

            np.save(
                sample_path,
                np.array(sequence, dtype=np.float32)
            )

            print("Saved:", sample_path.name)

            sample_number += 1
            sequence = []
            recording = False

    else:

        cv2.putText(
            frame,
            f"Phrase: {selected_phrase}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Press R to record | Q to quit",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    cv2.imshow("SignBridge AI - Phrase Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r") and not recording:

        recording = True
        sequence = []

        print("Recording phrase:", selected_phrase)

    elif key == ord("q"):
        break

# -----------------------------------------
# CLEANUP
# -----------------------------------------

cap.release()
cv2.destroyAllWindows()
holistic.close()

print("\nCollection session completed.")
print("Total samples for", selected_phrase, ":", sample_number)
