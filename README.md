# 🤟 Real-Time Sign Language Detector

A **web-based, real-time hand-gesture recognition** system built with Python,
OpenCV, and MediaPipe. No machine learning training required — detection is
done entirely with rule-based finger-landmark analysis.

Open your browser → see the annotated webcam feed → show your hand → done.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🎥 Live webcam stream | Browser-based MJPEG stream via Flask |
| 🤚 21-point landmark detection | Modern MediaPipe Tasks API (`HandLandmarker`) |
| 🔍 9 gestures recognised | 0-4, HI, GOOD, PEACE, PERFECT |
| 📊 Confidence & FPS display | Overlaid on video + stats panel |
| 🕐 Temporal smoothing | Majority-vote over last 12 frames, eliminates flicker |
| 📸 Snapshot download | Click Snapshot → PNG saved instantly |
| 🌐 Modern dark web UI | Fully responsive, works on any browser |
| 📖 Gesture guide | Interactive guide highlights the current gesture |
| ⏱ Session timer | Tracks how long you've been running |
| 🖐 Multi-hand support | Detects and labels both hands simultaneously |

---

## 🏗 Project Structure

```
sign-language-detector/
│
├── main.py            ← Flask server, MJPEG streaming, JSON API
├── hand_detector.py   ← MediaPipe Tasks API wrapper, bounding box drawing
├── gesture_utils.py   ← Rule-based gesture recognition + smoothing
├── requirements.txt   ← Python dependencies
├── hand_landmarker.task ← MediaPipe model weights bundle
├── README.md          ← This file
│
└── templates/
    └── index.html     ← Dark-themed responsive web UI
```

---

## ⚙️ Installation & Setup

### Step 1 — Clone / download the project

```bash
# If you downloaded a ZIP, unzip it first.
# Then open a terminal inside the project folder:
cd sign-language-detector
```

### Step 2 — (Recommended) Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The project uses the modern MediaPipe Tasks API (`mediapipe>=0.10.13`) and supports newer Python versions up to 3.13.

### Step 4 — Run the server

```bash
python main.py
```

You should see:
```
=======================================================
  Real-Time Sign Language Detector  (web mode)
  Searching for webcam …
=======================================================
[INFO]  Flask starting — visit  http://localhost:5000
```

### Step 5 — Open the browser

Navigate to **http://localhost:5000** — the live feed will start automatically.

---

## 🤚 Gesture Reference

| Gesture | What to do | Finger state |
|---------|-----------|-------------|
| **0** | Closed fist | All fingers down |
| **1** | Point up | Only index finger up |
| **2** | Gun shape | Thumb + Index up |
| **3** | Three fingers / ASL 3 | Index + Middle + Ring up OR Thumb + Index + Middle up |
| **4** | Four fingers | All except thumb |
| **HI** | Open palm | All 5 fingers up |
| **GOOD** | Thumbs up | Only thumb up |
| **PEACE** | V sign | Index + Middle up |
| **PERFECT** | Circle + spread | Thumb tip meets index tip, others up |

---

## 🔬 How Gesture Detection Works (Viva Ready)

MediaPipe gives us **21 landmark (x, y) points** on each hand.

```
        8  ← INDEX TIP          ← If tip.y < pip.y → finger UP
        |
        7
        |
        6  ← INDEX PIP (middle joint)
        |
        5  ← INDEX MCP (knuckle)
         \
          0  ← WRIST
```

### Finger Up/Down Logic

```python
# For index, middle, ring, pinky — compare Y coordinates:
finger_up = (landmarks[TIP_ID].y < landmarks[PIP_ID].y)
#                   ↑ tip is ABOVE pip on screen → finger extended

# For thumb — independent of Left/Right mirroring:
# Compare distance from thumb tip to pinky MCP vs thumb IP to pinky MCP
dist_tip = distance(thumb_tip, pinky_mcp)
dist_ip  = distance(thumb_ip, pinky_mcp)
thumb_up = dist_tip > dist_ip
```

### PERFECT (OK) Gesture

```python
# Calculate distance between thumb tip (4) and index tip (8)
dist = sqrt((tip4.x - tip8.x)² + (tip4.y - tip8.y)²)

# Normalise by hand size (wrist → middle knuckle)
normalised = dist / hand_size

# If the normalised distance is small → PERFECT!
is_ok = normalised < 0.38
```

### Temporal Smoothing

To prevent flickering, the last 12 frame labels are stored in a history buffer.
The **majority vote** wins. If the winning label appears in fewer than half the
frames, the previous stable label is kept instead. A 0.25-second cooldown
prevents switching faster than the human eye can read.

---

## 🛠 Common Errors & Fixes

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `Could not open webcam` | Camera index wrong or in use | Ensure no other app (like Zoom) is using the camera |
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | Old MediaPipe legacy code | Use the updated code employing the MediaPipe Tasks API |
| Black/grey video in browser | Browser blocked camera? | Check system camera permissions |
| Gesture flickers rapidly | Lighting too low | Improve room lighting |
| Wrong hand labelled | Happens on rare poses | Use dominant hand for cleaner results |
| `Address already in use` | Port 5000 busy | Change `port=5000` to `port=5001` in `main.py` |

---

## 🧪 Technologies Used

| Library | Purpose |
|---------|---------|
| **OpenCV** | Webcam access, image manipulation, drawing, JPEG encoding |
| **MediaPipe Tasks API** | 21-point hand landmark detection (`HandLandmarker`) |
| **Flask** | Web server, MJPEG stream, JSON API |
| **NumPy** | Numerical operations |
| **Python threading** | Camera runs in background thread, Flask serves requests |

---

## 🎓 Viva Questions & Answers

**Q1. What is MediaPipe?**
A1. MediaPipe is an open-source framework by Google that provides pre-built ML solutions. The Hands module detects 21 landmark points on each hand from a single RGB image, using a two-stage pipeline: a palm detector followed by a hand keypoint model. This project uses the modern MediaPipe Tasks API.

**Q2. Why don't you train a neural network?**
A2. The geometry of finger positions is deterministic — if a finger tip is above its middle joint, the finger is extended. Simple maths is faster, more explainable, and requires zero training data or GPU.

**Q3. What is temporal smoothing and why is it needed?**
A3. MediaPipe detects landmarks independently on every frame. Without smoothing, a slight hand wobble causes the gesture label to flicker every few frames. We store the last 12 predicted labels and take the majority vote, giving a stable output.

**Q4. How does the web stream work?**
A4. Flask serves a `multipart/x-mixed-replace` HTTP response (MJPEG). Each JPEG frame is written as a new part to the open HTTP connection. The browser `<img>` tag reads this stream and updates the displayed image automatically, creating a video effect without WebRTC.

**Q5. What is the role of each file?**
A5. `hand_detector.py` wraps MediaPipe Tasks API, `gesture_utils.py` converts landmarks to gesture labels, `main.py` ties everything together with Flask and runs the camera in a background thread, and `index.html` is the browser UI that polls a JSON API for live stats.

**Q6. How do you detect the PERFECT (OK) gesture differently from other gestures?**
A6. Instead of finger-state flags, we measure the Euclidean distance between the thumb tip (landmark 4) and the index tip (landmark 8), normalised by hand size. When this ratio is below 0.38, the fingertips are close enough to form the circle.

---

## 🚀 Future Improvements

- [ ] Add more ASL alphabet gestures (A–Z)
- [ ] Voice output with `pyttsx3` (uncomment in requirements.txt)
- [ ] Gesture-to-sentence builder (chain multiple gestures)
- [ ] WebSocket real-time push instead of polling
- [ ] Dark/light theme toggle in UI
- [ ] Export session gesture log as CSV
- [ ] Mobile PWA support

---

## 👨‍💻 Author

Built as a college mini-project demonstration.
Stack: Python · OpenCV · MediaPipe · Flask · HTML/CSS/JS
Approach: Rule-based (zero ML training)

---

*Press `Ctrl+C` in the terminal to stop the server.*