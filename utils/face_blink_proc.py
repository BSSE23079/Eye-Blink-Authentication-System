import cv2
import mediapipe as mp
import numpy as np


class FaceBlinkProcessor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        # Eye landmarks
        self.LEFT_EYE = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE = [362, 385, 387, 263, 373, 380]

    def get_ear(self, landmarks, eye_indices):
        pts = [np.array([landmarks[i].x, landmarks[i].y]) for i in eye_indices]
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        h = np.linalg.norm(pts[0] - pts[3])
        return (v1 + v2) / (2.0 * h)

    def get_face_signature(self, landmarks):
        """Creates a unique geometric signature of the face based on landmark distances."""
        # We pick specific anchor points (Nose, Forehead, Chin, Eyes)
        anchors = [1, 10, 152, 33, 263, 61, 291]
        signature = []
        for i in anchors:
            for j in anchors:
                if i != j:
                    dist = np.linalg.norm(
                        np.array([landmarks[i].x, landmarks[i].y]) -
                        np.array([landmarks[j].x, landmarks[j].y])
                    )
                    signature.append(dist)
        # Normalize the signature (so moving closer/further from camera doesn't break it)
        avg = sum(signature) / len(signature)
        return [s / avg for s in signature]

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        ear = 0
        signature = None

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            # Calculate EAR for blinks
            left_ear = self.get_ear(landmarks, self.LEFT_EYE)
            right_ear = self.get_ear(landmarks, self.RIGHT_EYE)
            ear = (left_ear + right_ear) / 2
            # Get geometric face signature
            signature = self.get_face_signature(landmarks)

        return ear, signature