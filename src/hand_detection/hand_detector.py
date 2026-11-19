
import cv2
import mediapipe as mp


class HandDetector:

    def __init__(self, max_hands=2, detection_confidence=0.7,
                 tracking_confidence=0.7):

        self.max_hands = max_hands

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

    def detect_hands(self, frame):

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb_frame)

        landmarks_list = []

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )

                hand_data = []

                for landmark in hand_landmarks.landmark:

                    hand_data.append([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                landmarks_list.append(hand_data)

        return frame, landmarks_list

    def close(self):
        self.hands.close()
