"""
main.py
"""

import io
import time
import threading
from collections import deque

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, send_file

from gesture_utils import GESTURE_INFO, GestureRecognizer
from hand_detector import HandDetector

# ── Flask app ──────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Shared state (written by camera thread, read by Flask routes) ──────────────
_lock  = threading.Lock()
_state = {
    "gesture"      : "None",
    "confidence"   : 0,
    "fps"          : 0,
    "hands_found"  : 0,
    "log"          : [],
    "snapshot"     : None,
    "camera_ok"    : False,   # frontend polls this to decide what to show
    "camera_index" : -1,      # which camera index was successfully opened
    "error_msg"    : "",      # human-readable error string
}

# ── Latest MJPEG frame ─────────────────────────────────────────────────────────
_latest_frame: bytes = b""


# ══════════════════════════════════════════════════════════════════════════════
#  PLACEHOLDER FRAME
#  Shown in the browser while the camera thread is still initialising.
#  Without this, the <img> tag stalls forever and shows the loading screen.
# ══════════════════════════════════════════════════════════════════════════════

def _make_placeholder(message: str = "Camera initialising …") -> bytes:
    """
    Build a dark 1280×720 JPEG with a status message in the centre.
    This is displayed in the browser until the real camera stream starts.
    """
    h, w = 720, 1280
    img  = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 24)   # dark blue-grey background

    # Simple spinner ring (12 dashes at increasing brightness)
    cx, cy, r = w // 2, h // 2, 44
    for i in range(12):
        angle  = i * 30 * np.pi / 180
        alpha  = int(255 * (i + 1) / 12)
        x1 = int(cx + (r - 12) * np.cos(angle))
        y1 = int(cy + (r - 12) * np.sin(angle))
        x2 = int(cx + r * np.cos(angle))
        y2 = int(cy + r * np.sin(angle))
        cv2.line(img, (x1, y1), (x2, y2), (alpha, alpha, alpha), 2)

    # Main status text
    font           = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _     = cv2.getTextSize(message, font, 0.8, 1)
    cv2.putText(img, message, ((w - tw) // 2, cy + r + 40),
                font, 0.8, (160, 160, 170), 1, cv2.LINE_AA)

    # Hint line
    hint = "Webcam must be connected and not used by another app (Zoom, Teams …)"
    (hw, _), _  = cv2.getTextSize(hint, font, 0.42, 1)
    cv2.putText(img, hint, ((w - hw) // 2, cy + r + 70),
                font, 0.42, (70, 70, 82), 1, cv2.LINE_AA)

    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return buf.tobytes()


# Build once at startup
_PLACEHOLDER_FRAME: bytes = _make_placeholder()


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA AUTO-DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def _open_camera():
    """
    Try camera indices 0, 1, 2, 3 in order.
    Returns (VideoCapture, index) for the first working camera,
    or (None, -1) if nothing is found.
    """
    for idx in range(4):
        print(f"[INFO]  Trying camera index {idx} …")
        try:
            cap = cv2.VideoCapture(idx)
            
            if not cap.isOpened():
                cap.release()
                continue

            # Set camera properties BEFORE reading
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffering

            # Read multiple frames to ensure stability
            for attempt in range(5):
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(f"[OK]    Camera {idx} opened at {actual_w}×{actual_h}")
                    return cap, idx
                if attempt < 4:
                    time.sleep(0.1)

            print(f"[WARN]  Camera {idx} opened but could not get valid frames after retries.")
            cap.release()

        except Exception as e:
            print(f"[ERROR] Exception trying camera {idx}: {e}")

    return None, -1


# ══════════════════════════════════════════════════════════════════════════════
#  HUD OVERLAY
# ══════════════════════════════════════════════════════════════════════════════

def _draw_hud(frame: np.ndarray,
              gesture: str, confidence: int,
              fps: int, hands: int) -> np.ndarray:
    """Draw the dark top bar, gesture label, confidence badge, FPS, hand dot."""
    h, w = frame.shape[:2]

    # Semi-transparent dark bar at the top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (12, 12, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    if gesture and gesture != "None":
        cv2.putText(frame, f"  {gesture}", (10, 48),
                    cv2.FONT_HERSHEY_DUPLEX, 1.35, (255, 255, 255), 2, cv2.LINE_AA)
        badge = f"{confidence}%"
        cv2.rectangle(frame, (w - 100, 14), (w - 10, 58), (0, 200, 100), -1, cv2.LINE_AA)
        cv2.putText(frame, badge, (w - 92, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (10, 10, 10), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "  Show your hand …", (10, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 120, 130), 2, cv2.LINE_AA)

    # FPS — bottom right
    cv2.putText(frame, f"FPS {fps:02d}", (w - 110, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)

    # Hands status dot — bottom left
    dot_color = (0, 255, 120) if hands > 0 else (80, 80, 80)
    cv2.circle(frame, (18, h - 18), 7, dot_color, -1, cv2.LINE_AA)
    hand_lbl = f"{hands} hand{'s' if hands != 1 else ''}" if hands else "no hands"
    cv2.putText(frame, hand_lbl, (32, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 180, 180), 1, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA THREAD
# ══════════════════════════════════════════════════════════════════════════════

def _camera_loop() -> None:
    """
    Runs in a background daemon thread.
    Captures frames → detects hands → recognises gestures → encodes JPEG.
    Writes everything to _state and _latest_frame (protected by _lock).
    """
    global _latest_frame

    detector   = HandDetector(max_hands=2, detection_conf=0.75, tracking_conf=0.75)
    recognizer = GestureRecognizer(history_len=12, cooldown_sec=0.25)

    # ── Open camera with auto-detection ──────────────────────────────────
    cap, cam_idx = _open_camera()

    if cap is None:
        err = ("No webcam found on indices 0-3. "
               "Ensure it is plugged in and not used by another app.")
        print(f"[ERROR] {err}")
        with _lock:
            _state["camera_ok"] = False
            _state["error_msg"] = err
            _latest_frame = _make_placeholder("No webcam found — check connection")
        return

    with _lock:
        _state["camera_ok"]    = True
        _state["camera_index"] = cam_idx

    prev_time = time.time()
    log_deque = deque(maxlen=8)

    print("[INFO]  Camera loop running. Visit  http://localhost:5000")

    while True:
        try:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN]  Empty frame received, retrying …")
                with _lock:
                    _latest_frame = _make_placeholder("Reconnecting to camera …")
                time.sleep(0.1)
                continue

            # Verify frame is valid
            if frame.size == 0:
                print("[WARN]  Frame has zero size, skipping …")
                time.sleep(0.05)
                continue
        except cv2.error as e:
            print(f"[WARN]  OpenCV error reading frame: {e}, retrying …")
            time.sleep(0.1)
            continue
        except Exception as e:
            print(f"[WARN]  Error reading frame: {e}, retrying …")
            time.sleep(0.1)
            continue

        # Flip horizontally for mirror / selfie effect
        frame = cv2.flip(frame, 1)

        # ── Detect hands ─────────────────────────────────────────────────
        frame, hands_data = detector.find_hands(frame, draw_landmarks=True)

        best_gesture, best_confidence = "None", 0

        for hand in hands_data:
            gesture, conf = recognizer.recognize(
                hand["landmarks"], hand["hand_type"]
            )
            color = (0, 220, 120) if gesture != "None" else (255, 165, 60)
            detector.draw_bounding_box(
                frame, hand["bbox"], color=color,
                label=f'{hand["hand_type"]} | {gesture}',
            )
            if conf > best_confidence:
                best_gesture, best_confidence = gesture, conf

        if best_gesture != "None":
            if not log_deque or log_deque[-1] != best_gesture:
                log_deque.append(best_gesture)

        # ── FPS ───────────────────────────────────────────────────────────
        now       = time.time()
        fps       = int(1.0 / max(now - prev_time, 1e-9))
        prev_time = now

        # ── Draw HUD overlay ──────────────────────────────────────────────
        frame = _draw_hud(frame, best_gesture, best_confidence,
                          fps, len(hands_data))

        # ── Encode to JPEG ────────────────────────────────────────────────
        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ret:
            continue
        jpg = buf.tobytes()

        # ── Write shared state (thread-safe) ──────────────────────────────
        with _lock:
            _latest_frame           = jpg
            _state["gesture"]       = best_gesture
            _state["confidence"]    = best_confidence
            _state["fps"]           = fps
            _state["hands_found"]   = len(hands_data)
            _state["log"]           = list(log_deque)
            _state["snapshot"]      = jpg

    cap.release()


# ══════════════════════════════════════════════════════════════════════════════
#  MJPEG GENERATOR
# ══════════════════════════════════════════════════════════════════════════════

def _gen_frames():
    """
    Generator that yields MJPEG parts to the browser.

    THE KEY FIX:
    We always yield _PLACEHOLDER_FRAME when _latest_frame is empty.
    This means the browser <img> tag gets a valid JPEG immediately on
    page load, even before the camera thread has opened the device.
    Without this, the browser hangs silently and the loading screen
    never disappears.
    """
    while True:
        with _lock:
            frame = _latest_frame or _PLACEHOLDER_FRAME

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.033)   # ~30 fps — browser renders faster than this anyway


# ══════════════════════════════════════════════════════════════════════════════
#  FLASK ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html", gesture_info=GESTURE_INFO)


@app.route("/video_feed")
def video_feed():
    """MJPEG stream endpoint — used as  <img src="/video_feed">  in the HTML."""
    return Response(
        _gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/gesture_data")
def gesture_data():
    """JSON endpoint polled every ~400 ms by the frontend JavaScript."""
    with _lock:
        data = {k: v for k, v in _state.items() if k != "snapshot"}
    return jsonify(data)


@app.route("/camera_status")
def camera_status():
    """
    Lightweight endpoint the frontend can poll during startup to show
    a specific error message if the camera failed to open.
    """
    with _lock:
        return jsonify({
            "camera_ok"   : _state["camera_ok"],
            "camera_index": _state["camera_index"],
            "error_msg"   : _state["error_msg"],
        })


@app.route("/snapshot")
def snapshot():
    """Save and download the current annotated frame as a PNG file."""
    with _lock:
        raw = _state.get("snapshot")
    if not raw:
        return "No frame yet — wait for the camera to start.", 503

    nparr        = np.frombuffer(raw, dtype=np.uint8)
    img          = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    ret, buf     = cv2.imencode(".png", img)
    if not ret:
        return "PNG encoding failed.", 500

    filename = f"sign_detector_{int(time.time())}.png"
    return send_file(
        io.BytesIO(buf.tobytes()),
        mimetype       = "image/png",
        as_attachment  = True,
        download_name  = filename,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print("  Real-Time Sign Language Detector  (web mode)")
    print("  Searching for webcam …")
    print("=" * 55)

    # Start camera in daemon thread (auto-stops when Flask exits)
    cam_thread = threading.Thread(target=_camera_loop, daemon=True, name="CameraThread")
    cam_thread.start()

    print("[INFO]  Flask starting — visit  http://localhost:5000")

    app.run(
        host         = "0.0.0.0",
        port         = 5000,
        debug        = False,     
        threaded     = True,       
        use_reloader = False,     
    )