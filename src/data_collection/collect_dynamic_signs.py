
import cv2
import mediapipe as mp
import numpy as np
import os
import time

# Configuration
SEQUENCE_LENGTH = 30
SEQUENCES_PER_SIGN = 100
SIGNS = ["J", "Z"]

DATA_PATH = "data/dynamic"

os.makedirs(DATA_PATH, exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def extract_landmarks(hand_landmarks):
    """Extract 63 wrist-relative hand landmark features."""

    wrist = hand_landmarks.landmark[0]
    landmarks = []

    for point in hand_landmarks.landmark:
        landmarks.extend([
            point.x - wrist.x,
            point.y - wrist.y,
            point.z - wrist.z
        ])

    landmarks = np.array(landmarks, dtype=np.float32)

    scale = max(np.max(np.abs(landmarks)), 1e-6)
    landmarks = landmarks / scale

    return landmarks


camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Camera could not be opened.")
    hands.close()
    raise SystemExit

print("\nSIGNBRIDGE AI - DYNAMIC DATA COLLECTOR")
print("--------------------------------------")
print("Signs:", SIGNS)
print("Press SPACE to start collecting a sequence.")
print("Press Q to quit.")

try:
    for sign in SIGNS:

        sign_path = os.path.join(DATA_PATH, sign)
        os.makedirs(sign_path, exist_ok=True)

        existing = len([
            name for name in os.listdir(sign_path)
            if name.endswith(".npy")
        ])

        print(f"\nCollecting sign: {sign}")

        for sequence_number in range(
            existing, SEQUENCES_PER_SIGN
        ):

            frames = []
            recording = False

            while True:

                success, frame = camera.read()

                if not success:
                    print("Camera frame error.")
                    break

                # Match the mirrored camera view used in alphabet collection
                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                detected = False

                if results.multi_hand_landmarks:
                    detected = True

                    hand = results.multi_hand_landmarks[0]

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    if recording:
                        frames.append(
                            extract_landmarks(hand)
                        )

                cv2.putText(
                    frame,
                    f"Sign: {sign}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Sequence: {sequence_number + 1}/{SEQUENCES_PER_SIGN}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                if not recording:
                    message = (
                        "Hand detected - SPACE to record"
                        if detected else "Show your hand"
                    )
                else:
                    message = (
                        f"Recording: {len(frames)}/{SEQUENCE_LENGTH}"
                    )

                cv2.putText(
                    frame,
                    message,
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    "SignBridge AI - Dynamic Collection",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    raise KeyboardInterrupt

                if key == 32 and not recording and detected:
                    frames = []
                    recording = True

                if recording and len(frames) >= SEQUENCE_LENGTH:

                    sequence = np.array(
                        frames[:SEQUENCE_LENGTH],
                        dtype=np.float32
                    )

                    filename = os.path.join(
                        sign_path,
                        f"{sequence_number}.npy"
                    )

                    np.save(filename, sequence)

                    print(
                        f"Saved {sign} sequence "
                        f"{sequence_number + 1}"
                    )

                    break

            if not success:
                break

        print(f"Completed sign: {sign}")

except KeyboardInterrupt:
    print("\nCollection stopped.")

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()

print("\nDynamic dataset collection finished.")
