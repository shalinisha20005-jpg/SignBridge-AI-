
import cv2
import mediapipe as mp
import csv
import os

# Dataset settings
DATASET_PATH = "data/processed/isl_alphabet_landmarks.csv"
SAMPLES_PER_LETTER = 100

os.makedirs("data/processed", exist_ok=True)

# Create CSV with column names
if not os.path.exists(DATASET_PATH):
    columns = ["label"] + [
        f"{axis}{i}"
        for i in range(21)
        for axis in ["x", "y", "z"]
    ]

    with open(DATASET_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)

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

print("\nSIGNBRIDGE AI - ISL DATASET COLLECTOR")
print("-------------------------------------")
print("Enter one alphabet at a time.")
print("Show the correct ISL hand gesture.")
print("Press SPACE to capture a sample.")
print("Press Q to quit.\n")

try:
    while True:

        label = input(
            "Enter alphabet (A-Z) or type EXIT: "
        ).strip().upper()

        if label == "EXIT":
            break

        if len(label) != 1 or label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            print("Please enter one valid letter from A to Z.")
            continue

        captured = 0

        print(f"\nCollecting samples for {label}...")

        while captured < SAMPLES_PER_LETTER:

            success, frame = camera.read()

            if not success:
                print("Could not read camera frame.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb_frame)

            hand_detected = False

            if results.multi_hand_landmarks:

                hand_landmarks = results.multi_hand_landmarks[0]

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                hand_detected = True

            cv2.putText(
                frame,
                f"Letter: {label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Samples: {captured}/{SAMPLES_PER_LETTER}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "SPACE: Capture | Q: Quit",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "SignBridge AI - Dataset Collection",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                raise KeyboardInterrupt

            if key == 32:

                if not hand_detected:
                    print("No hand detected. Try again.")
                    continue

                landmarks = results.multi_hand_landmarks[0]

                coordinates = []

                for landmark in landmarks.landmark:
                    coordinates.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                # Normalize coordinates relative to wrist
                wrist_x = coordinates[0]
                wrist_y = coordinates[1]
                wrist_z = coordinates[2]

                normalized = []

                for i in range(0, len(coordinates), 3):
                    normalized.extend([
                        coordinates[i] - wrist_x,
                        coordinates[i + 1] - wrist_y,
                        coordinates[i + 2] - wrist_z
                    ])

                scale = max(
                    max(abs(value) for value in normalized),
                    1e-6
                )

                normalized = [
                    value / scale for value in normalized
                ]

                with open(
                    DATASET_PATH, "a", newline=""
                ) as file:

                    writer = csv.writer(file)
                    writer.writerow([label] + normalized)

                captured += 1

                print(
                    f"{label}: {captured}/{SAMPLES_PER_LETTER} saved"
                )

        print(f"\nCompleted collection for {label}.")

except KeyboardInterrupt:
    print("\nCollection stopped by user.")

finally:
    camera.release()
    hands.close()
    cv2.destroyAllWindows()

print("\nDataset saved at:", DATASET_PATH)
