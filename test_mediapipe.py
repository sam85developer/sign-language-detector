import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

print('MediaPipe version:', mp.__version__)

try:
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
    detector = vision.HandLandmarker.create_from_options(options)
    print('SUCCESS: Can access MediaPipe Tasks API for HandLandmarker.')
except Exception as e:
    print('FAIL: MediaPipe Tasks API -', str(e))
