
import cv2

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera connected! Press Q to close.", flush=True)

while True:
    success, frame = camera.read()
    print("Frame received:", success, flush=True)

    if not success:
        print("Unable to read camera frame.")
        break

    cv2.imshow("SignBridge AI - Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
