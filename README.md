# Accessibility Suite

> A real-time, hands-free computer control system powered by computer vision and AI hand tracking.

Built for users with motor impairments, repetitive strain injuries, or anyone who wants a touchless way to interact with their PC. The system tracks your hand through a standard webcam and translates gestures into mouse clicks, cursor movement, scrolling, and keyboard shortcuts — no physical input devices required.

---

## Demo

| Gesture | Action |
|---|---|
| Index finger up | Move cursor |
| Pinch (thumb + index) | Left click |
| Pinch and hold (0.3s) + move | Drag and drop |
| Pinch and hold (1.5s) | Right click |
| Fist | Switch windows (Alt+Tab) |
| Peace sign (index + middle) | Show desktop (Win+D) |
| Thumb up | Scroll up |
| Pinky up | Scroll down |
| Open palm (5 fingers) | Toggle pause/resume |

---

## How It Works

Each webcam frame is processed through a five-stage pipeline:

1. **Capture** — OpenCV reads from the default webcam
2. **Mirror & Convert** — Frame is flipped horizontally and converted BGR → RGB
3. **Landmark Detection** — MediaPipe's `HandLandmarker` extracts 21 3D hand landmarks
4. **Gesture Recognition** — Landmark data is mapped to actions via finger-counting logic and a pinch state machine
5. **System Output** — PyAutoGUI executes mouse/keyboard events; a HUD overlay displays the detected gesture

Cursor movement is smoothed with an exponential moving average filter to eliminate jitter. A cooldown system and safety guards prevent accidental triggers.

---

## Tech Stack

| Library | Role |
|---|---|
| **Python 3.9+** | Runtime |
| **OpenCV** | Webcam capture, image processing, HUD overlay |
| **MediaPipe** | Real-time hand landmark detection (21 points, no GPU required) |
| **PyAutoGUI** | System-level mouse and keyboard automation |

---

## Getting Started

### Prerequisites

- Python 3.9 or later
- A working webcam
- Windows (hotkeys are Windows-specific; macOS users should update the modifier keys in `main.py`)

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/accessibility-suite.git
cd accessibility-suite

# Install dependencies
pip install -r requirements.txt

# Download the hand tracking model (~14 MB)
python setup_models.py
```

### Run

```bash
python main.py
```

Press `q` to quit.

---

## Project Structure

```
accessibility-suite/
├── main.py              # Application entry point — camera loop, gesture logic, output
├── setup_models.py      # Downloads the MediaPipe hand landmark model
├── requirements.txt     # Python dependencies
├── models/              # Created by setup_models.py (git-ignored)
│   └── hand_landmarker.task
├── .gitignore
└── README.md
```

---

## Safety Mechanisms

- **1.5s cooldown** on discrete gestures to prevent repeated triggers
- **0.5s post-pinch guard** to avoid accidental actions after releasing a pinch
- **Pinch override** blocks discrete gestures while a pinch is active
- **Drag cleanup** releases the mouse if the user pauses mid-drag
- **Confidence threshold** (0.7) on landmark detection to filter noise

---

## License

This project is open source. See the repository for license details.
