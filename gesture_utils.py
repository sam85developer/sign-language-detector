import math
import time
from collections import Counter

GESTURE_INFO = {
    "0"    : {"emoji": "✊", "desc": "Closed fist",           "color": "#ef4444"},
    "1"    : {"emoji": "☝️",  "desc": "Index finger up",       "color": "#f97316"},
    "2"    : {"emoji": "✌️",  "desc": "Thumb + Index (gun)",   "color": "#eab308"},
    "3"    : {"emoji": "🤟",  "desc": "Three fingers up",      "color": "#22c55e"},
    "4"    : {"emoji": "🖐️",  "desc": "Four fingers (no thumb)","color": "#06b6d4"},
    "HI"   : {"emoji": "🖐️",  "desc": "Open palm",             "color": "#6366f1"},
    "GOOD": {"emoji": "👍",  "desc": "Thumbs up",             "color": "#a855f7"},
    "PEACE": {"emoji": "✌️",  "desc": "Peace / Victory sign",  "color": "#ec4899"},
    "PERFECT": {"emoji": "👌",  "desc": "Thumb-index circle",    "color": "#10b981"},
    "None" : {"emoji": "🤷",  "desc": "No gesture detected",   "color": "#6b7280"},
}

class GestureRecognizer:
    TIP_IDS = [4,  8,  12, 16, 20]
    PIP_IDS = [3,  6,  10, 14, 18]

    def __init__(self, history_len: int = 12, cooldown_sec: float = 0.25):
        self._history     : list  = []
        self._history_len : int   = history_len
        self._last_gesture: str   = "None"
        self._last_change : float = 0.0
        self._cooldown    : float = cooldown_sec

    def recognize(self, landmarks: list, hand_type: str = "Right") -> tuple:
        if not landmarks or len(landmarks) < 21:
            return "None", 0

        if self._is_ok(landmarks):
            raw, conf = "OK", 92
        else:
            fingers = self._finger_states(landmarks, hand_type)
            raw, conf = self._map_gesture(fingers)

        smoothed = self._smooth(raw)
        return smoothed, conf

    def _finger_states(self, lm: list, hand_type: str) -> list:
        fingers = []

        # Thumb logic: independent of Left/Right mirroring
        # If thumb is extended, its tip is further from the pinky MCP than its IP joint is.
        dist_tip_pinky = self._dist(lm[4], lm[17])
        dist_ip_pinky  = self._dist(lm[3], lm[17])
        fingers.append(1 if dist_tip_pinky > dist_ip_pinky else 0)

        for tip_id, pip_id in zip(self.TIP_IDS[1:], self.PIP_IDS[1:]):
            fingers.append(1 if lm[tip_id][1] < lm[pip_id][1] else 0)

        return fingers

    def _map_gesture(self, fingers: list) -> tuple:
        mapping = {
            (0, 0, 0, 0, 0): ("0",     95),
            (1, 0, 0, 0, 0): ("GOOD", 93),
            (0, 1, 0, 0, 0): ("1",     95),
            (1, 1, 0, 0, 0): ("2",     90),
            (0, 1, 1, 0, 0): ("PEACE", 93),
            (1, 1, 1, 0, 0): ("3",     95), # ASL 3
            (0, 1, 1, 1, 0): ("3",     95), # 3 fingers
            (0, 1, 1, 1, 1): ("4",     95),
            (1, 1, 1, 1, 1): ("HI",    98),
        }
        return mapping.get(tuple(fingers), ("None", 0))

    def _is_ok(self, lm: list) -> bool:
        thumb_tip  = lm[4]
        index_tip  = lm[8]
        wrist      = lm[0]
        middle_mcp = lm[9]

        tip_dist  = self._dist(thumb_tip, index_tip)
        hand_size = self._dist(wrist, middle_mcp)

        if hand_size < 1:
            return False

        normalised = tip_dist / hand_size

        middle_up = lm[12][1] < lm[10][1]
        ring_up   = lm[16][1] < lm[14][1]

        return normalised < 0.38 and (middle_up or ring_up)

    def _smooth(self, gesture: str) -> str:
        self._history.append(gesture)
        if len(self._history) > self._history_len:
            self._history.pop(0)

        most_common, count = Counter(self._history).most_common(1)[0]

        if count < self._history_len // 2:
            return self._last_gesture

        now = time.time()
        if most_common != self._last_gesture:
            if (now - self._last_change) < self._cooldown:
                return self._last_gesture
            self._last_gesture = most_common
            self._last_change  = now

        return self._last_gesture

    @staticmethod
    def _dist(p1: tuple, p2: tuple) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])
