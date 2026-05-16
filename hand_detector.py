import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandDetector:
    def __init__(self, max_hands: int = 2,
                 detection_conf: float = 0.75,
                 tracking_conf: float = 0.75):
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=tracking_conf,
            min_tracking_confidence=tracking_conf,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def find_hands(self, frame: np.ndarray,
                   draw_landmarks: bool = True) -> tuple:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        results = self.detector.detect(mp_image)

        hands_data = []

        if results.hand_landmarks:
            h, w = frame.shape[:2]

            for idx, hand_lm in enumerate(results.hand_landmarks):
                if draw_landmarks:
                    vision.drawing_utils.draw_landmarks(
                        frame,
                        hand_lm,
                        vision.HandLandmarksConnections.HAND_CONNECTIONS,
                        vision.drawing_styles.get_default_hand_landmarks_style(),
                        vision.drawing_styles.get_default_hand_connections_style(),
                    )

                landmarks = []
                for lm in hand_lm:
                    landmarks.append((int(lm.x * w), int(lm.y * h)))

                hand_type = "Unknown"
                if results.handedness and len(results.handedness) > idx:
                    cat = results.handedness[idx][0]
                    hand_type = cat.category_name if cat.category_name else cat.display_name

                xs  = [p[0] for p in landmarks]
                ys  = [p[1] for p in landmarks]
                pad = 28
                bbox = (
                    max(0, min(xs) - pad),
                    max(0, min(ys) - pad),
                    max(xs) - min(xs) + 2 * pad,
                    max(ys) - min(ys) + 2 * pad,
                )

                hands_data.append({
                    'landmarks' : landmarks,
                    'hand_type' : hand_type,
                    'bbox'      : bbox,
                })

        return frame, hands_data

    def draw_bounding_box(self, frame: np.ndarray, bbox: tuple,
                          color: tuple = (0, 255, 100),
                          label: str   = "") -> np.ndarray:
        x, y, w, h = bbox
        cl = 22
        th = 3

        cv2.line(frame, (x,     y),     (x + cl, y),      color, th)
        cv2.line(frame, (x,     y),     (x,      y + cl),  color, th)
        cv2.line(frame, (x + w, y),     (x+w-cl, y),       color, th)
        cv2.line(frame, (x + w, y),     (x + w,  y + cl),  color, th)
        cv2.line(frame, (x,     y + h), (x + cl, y + h),   color, th)
        cv2.line(frame, (x,     y + h), (x,      y+h-cl),  color, th)
        cv2.line(frame, (x + w, y + h), (x+w-cl, y + h),   color, th)
        cv2.line(frame, (x + w, y + h), (x + w,  y+h-cl),  color, th)

        if label:
            (tw, tf), _ = cv2.getTextSize(label,
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame,
                          (x, y - tf - 12),
                          (x + tw + 10, y),
                          (0, 0, 0), -1)
            cv2.putText(frame, label, (x + 5, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        return frame
