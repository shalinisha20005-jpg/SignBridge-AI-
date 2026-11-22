import cv2
import mediapipe as mp
import numpy as np
import os

# ==================================================
# CONFIGURATION
# ==================================================

SEQUENCE_LENGTH = 30
SEQUENCES_PER_SIGN = 100

# Existing signs + new signs
SIGNS = [
    "J",
    "Z",
    "HELLO",
    "THANK_YOU",
    "PLEASE",
    "SORRY"
]

DATA_PATH = "data/dynamic"

os.makedirs(DATA_PATH, exist_ok=True)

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
# LANDMARK EXTRACTION
# ==================================================

def extract_landmarks(hand_landmarks):

    wrist = hand_landmarks.landmark[0]

    landmarks = []

    for point in hand_landmarks.landmark:

        landmarks.extend([
            point.x - wrist.x,
            point.y - wrist.y,
            point.z - wrist.z
        ])

    landmarks = np.array(
        landmarks,
        dtype=np.float32
    )

    scale = max(
        np.max(np.abs(landmarks)),
        1e-6
    )

    landmarks = landmarks / scale

    return landmarks


# ==================================================
# CAMERA SETUP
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
# INSTRUCTIONS
# ==================================================

print("\n======================================")
print("SIGNBRIDGE AI - DYNAMIC DATA COLLECTOR")
print("======================================")

print("\nSigns to collect:")
print(SIGNS)

print("\nInstructions:")
print("1. Show the correct sign.")
print("2. Wait until your hand is detected.")
print("3. Press SPACE to record.")
print("4. Perform the sign naturally.")
print("5. Wait until 30 frames are collected.")
print("6. Press Q to quit.")

# ==================================================
# DATA COLLECTION
# ==================================================

try:

    for sign in SIGNS:

        sign_path = os.path.join(
            DATA_PATH,
            sign
        )

        os.makedirs(
            sign_path,
            exist_ok=True
        )

        existing_files = [
            file for file in os.listdir(sign_path)
            if file.endswith(".npy")
        ]

        # Count existing sequences
        existing_count = len(existing_files)

        if existing_count >= SEQUENCES_PER_SIGN:

            print(
                f"\n{sign}: Dataset already complete "
                f"({existing_count} sequences). Skipping."
            )

            continue

        print("\n--------------------------------------")
        print(f"Collecting sign: {sign}")
        print(
            f"Existing sequences: {existing_count}"
        )
        print(
            f"Remaining: "
            f"{SEQUENCES_PER_SIGN - existing_count}"
        )
        print("--------------------------------------")

        # Continue from existing sequence count
        sequence_number = existing_count

        while sequence_number < SEQUENCES_PER_SIGN:

            frames = []

            recording = False

            while True:

                success, frame = camera.read()

                if not success:

                    print("Camera frame error.")

                    break

                # Mirror camera
                frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = hands.process(rgb)

                detected = False

                # ----------------------------------
                # HAND DETECTION
                # ----------------------------------

                if results.multi_hand_landmarks:

                    detected = True

                    hand = (
                        results.multi_hand_landmarks[0]
                    )

                    mp_draw.draw_landmarks(
                        frame,
                        hand,
                        mp_hands.HAND_CONNECTIONS
                    )

                    # Collect landmarks
                    if recording:

                        frames.append(
                            extract_landmarks(hand)
                        )

                # ----------------------------------
                # DISPLAY INFORMATION
                # ----------------------------------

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
                    f"Sequence: "
                    f"{sequence_number + 1}/"
                    f"{SEQUENCES_PER_SIGN}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # ----------------------------------
                # STATUS MESSAGE
                # ----------------------------------

                if not recording:

                    if detected:

                        message = (
                            "Hand detected - "
                            "Press SPACE to record"
                        )

                    else:

                        message = (
                            "Show your hand"
                        )

                else:

                    message = (
                        f"Recording: "
                        f"{len(frames)}/"
                        f"{SEQUENCE_LENGTH}"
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

                # ----------------------------------
                # DISPLAY CAMERA
                # ----------------------------------

                cv2.imshow(
                    "SignBridge AI - "
                    "Dynamic Collection",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                # Quit
                if key == ord("q"):

                    raise KeyboardInterrupt

                # Start recording
                if (
                    key == 32
                    and not recording
                    and detected
                ):

                    frames = []

                    recording = True

                    print(
                        f"Recording {sign}: "
                        f"{sequence_number + 1}"
                    )

                # ----------------------------------
                # SAVE SEQUENCE
                # ----------------------------------

                if (
                    recording
                    and len(frames)
                    >= SEQUENCE_LENGTH
                ):

                    sequence = np.array(
                        frames[:SEQUENCE_LENGTH],
                        dtype=np.float32
                    )

                    filename = os.path.join(
                        sign_path,
                        f"{sequence_number}.npy"
                    )

                    np.save(
                        filename,
                        sequence
                    )

                    print(
                        f"Saved {sign} sequence "
                        f"{sequence_number + 1}/"
                        f"{SEQUENCES_PER_SIGN}"
                    )

                    sequence_number += 1

                    break

            if not success:

                break

        print(
            f"\nCompleted sign: {sign}"
        )


except KeyboardInterrupt:

    print("\nCollection stopped by user.")


finally:

    camera.release()

    hands.close()

    cv2.destroyAllWindows()


print("\n======================================")
print("DATA COLLECTION FINISHED")
print("======================================")