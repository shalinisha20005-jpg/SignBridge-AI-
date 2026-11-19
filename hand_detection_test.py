
import cv2
from src.hand_detection.hand_detector import HandDetector

detector = HandDetector(max_hands=2)

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("Camera could not be opened.")
    detector.close()
    exit()

print("SignBridge AI - Hand Detection Started")
print("Show your hand to the camera. Press Q to quit.")

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    frame = cv2.flip(frame, 1)

    frame, landmarks = detector.detect_hands(frame)

    hand_count = len(landmarks)

    cv2.putText(
        frame,
        f"Hands Detected: {hand_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("SignBridge AI - Hand Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()
