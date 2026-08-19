import cv2
import mediapipe as mp
import pyautogui
import time
import math
import os
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models/hand_landmarker.task")
CAM_INDEX = 0
COOLDOWN = 1.5
PAUSE_COOLDOWN = 0.5
PINCH_THRESH = 0.04
DRAG_DELAY = 0.3
RIGHT_CLICK_DELAY = 1.5

DEAD_ZONE = 0.008
FINGER_MARGIN = 0.03
MODE_SWITCH_HYSTERESIS = 0.25
GRACE_PERIOD = 0.4
CURVE_POWER = 0.7

GESTURE_MAP = {
    "open_hand":  "Cursor Mode",
    "fist":       "Switch Window",
    "peace":      "Show Desktop",
    "thumb_up":   "Scroll Up",
    "pinky_up":   "Scroll Down",
    "palm":       "Pause",
}

if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file not found at {MODEL_PATH}")
    print("Please run: python setup_models.py")
    exit(1)

base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7
)
hand_landmarker = vision.HandLandmarker.create_from_options(options)

screen_w, screen_h = pyautogui.size()
cap = cv2.VideoCapture(CAM_INDEX)

smooth_x, smooth_y = screen_w // 2, screen_h // 2
paused = False
pinching = False
dragging = False
pinch_start = 0.0
right_clicked = False
drag_started = False
last_action = 0.0
last_pause = 0.0
last_pinch_release = 0.0
last_frame_time = time.time()
current_mode = "idle"
mode_entered_at = 0.0


def fingers_up(lm):
    f = []
    thumb_tip_x = lm[4].x
    thumb_ip_x = lm[3].x
    thumb_mcp_x = lm[2].x
    thumb_extended = abs(thumb_tip_x - thumb_mcp_x) > abs(thumb_ip_x - thumb_mcp_x) + FINGER_MARGIN
    f.append(1 if thumb_extended else 0)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for tip, pip in zip(tips, pips):
        f.append(1 if lm[tip].y < lm[pip].y - FINGER_MARGIN else 0)
    return f


def detect_gesture(lm):
    f = fingers_up(lm)
    thumb, index, middle, ring, pinky = f
    count = sum(f)

    idx = lm[8]
    thb = lm[4]
    dist = math.sqrt((thb.x - idx.x)**2 + (thb.y - idx.y)**2)
    pinched = dist < PINCH_THRESH

    if pinched:
        return "pinch", f

    if count == 0:
        return "fist", f

    if thumb and not index and not middle and not ring and not pinky:
        return "thumb_up", f

    if pinky and not thumb and not index and not middle and not ring:
        return "pinky_up", f

    if index and middle and not ring and not pinky:
        return "peace", f

    if count == 5:
        return "palm", f

    if count >= 3:
        return "open_hand", f

    if count == 1 and index:
        return "open_hand", f

    return "unknown", f


def to_screen(x, y):
    nx = abs(x * 2 - 1)
    ny = abs(y * 2 - 1)
    dx = math.pow(nx, CURVE_POWER) * (1 if x >= 0.5 else -1)
    dy = math.pow(ny, CURVE_POWER) * (1 if y >= 0.5 else -1)
    sx = int((dx * 0.5 + 0.5) * screen_w)
    sy = int((dy * 0.5 + 0.5) * screen_h)
    return max(0, min(screen_w - 1, sx)), max(0, min(screen_h - 1, sy))


CONNS = [
    (0,1),(1,2),(2,3),(3,4),
    (5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
    (0,5),(5,9),(9,13),(13,17),(0,17)
]


def apply_smoothing(current, target, dt):
    rate = 1 - math.exp(-12 * dt)
    return int(current + (target - current) * rate)


def move_cursor(tx, ty, dt):
    global smooth_x, smooth_y
    new_x = apply_smoothing(smooth_x, tx, dt)
    new_y = apply_smoothing(smooth_y, ty, dt)
    dist = math.hypot(new_x - smooth_x, new_y - smooth_y)
    if dist < 1:
        return
    smooth_x, smooth_y = new_x, new_y
    pyautogui.moveTo(smooth_x, smooth_y)


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_landmarker.detect(mp_img)

    now = time.time()
    dt = now - last_frame_time
    last_frame_time = now
    if dt <= 0 or dt > 0.5:
        dt = 1 / 30

    hud = "Waiting..."
    gesture = "none"

    if result.hand_landmarks:
        for lm in result.hand_landmarks:
            for p in lm:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 2, (0, 255, 0), 1)

            for a, b in CONNS:
                p1 = (int(lm[a].x * w), int(lm[a].y * h))
                p2 = (int(lm[b].x * w), int(lm[b].y * h))
                cv2.line(frame, p1, p2, (0, 255, 0), 1)

            gesture, f = detect_gesture(lm)
            idx = lm[8]

            if gesture == "palm" and now - last_pause > PAUSE_COOLDOWN:
                paused = not paused
                last_pause = now
                hud = "PAUSED" if paused else "RESUMED"
                if paused and dragging:
                    pyautogui.mouseUp()
                    dragging = False
                    pinching = False
                current_mode = "idle"
                continue

            if paused:
                hud = "PAUSED"
                continue

            if gesture == "pinch" and not pinching:
                pinching = True
                pinch_start = now
                drag_started = False
                right_clicked = False

            if pinching:
                hold = now - pinch_start
                pinched = gesture == "pinch"
                if pinched:
                    if hold >= RIGHT_CLICK_DELAY and not right_clicked:
                        pyautogui.click(button='right')
                        hud = "Right Click"
                        right_clicked = True
                    elif hold >= DRAG_DELAY and not drag_started and not right_clicked:
                        pyautogui.mouseDown()
                        dragging = True
                        drag_started = True
                        hud = "Dragging"
                    elif dragging:
                        hud = "Dragging"
                    elif hold >= 0.15:
                        hud = "Pinching..."
                else:
                    if dragging:
                        pyautogui.mouseUp()
                        dragging = False
                        hud = "Drop"
                    elif not right_clicked:
                        pyautogui.click()
                        hud = "Left Click"
                    pinching = False
                    last_pinch_release = now
                    current_mode = "idle"
                    continue

            if gesture == "open_hand" and not pinching:
                new_mode = "cursor"
                if current_mode != "cursor":
                    if now - mode_entered_at < MODE_SWITCH_HYSTERESIS:
                        hud = "Cursor Mode"
                    else:
                        current_mode = "cursor"
                        mode_entered_at = now
                else:
                    tx, ty = to_screen(idx.x, idx.y)
                    move_cursor(tx, ty, dt)
                    hud = "Cursor Mode"

            if dragging:
                current_mode = "drag"
                tx, ty = to_screen(idx.x, idx.y)
                move_cursor(tx, ty, dt)
                hud = "Dragging"

            if not pinching and current_mode == "cursor":
                pass
            elif not pinching and now - last_action > COOLDOWN and now - last_pinch_release > 0.5:
                time_in_mode = now - mode_entered_at
                if time_in_mode < GRACE_PERIOD:
                    if gesture in GESTURE_MAP:
                        hud = GESTURE_MAP[gesture]
                elif gesture == "fist":
                    pyautogui.hotkey("alt", "tab")
                    hud = "Switch Window"
                    last_action = now
                    current_mode = "idle"
                elif gesture == "peace":
                    pyautogui.hotkey("win", "d")
                    hud = "Show Desktop"
                    last_action = now
                    current_mode = "idle"
                elif gesture == "thumb_up":
                    pyautogui.press("pgup")
                    hud = "Scroll Up"
                    last_action = now
                elif gesture == "pinky_up":
                    pyautogui.press("pgdn")
                    hud = "Scroll Down"
                    last_action = now

    if not result.hand_landmarks:
        hud = "No hand detected"
        current_mode = "idle"
    elif hud == "Waiting...":
        hud = GESTURE_MAP.get(gesture, "Waiting...")

    cv2.rectangle(frame, (0, h - 50), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"Gesture: {hud}", (20, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if paused:
        cv2.putText(frame, "PAUSED - Show open palm to resume", (w // 2 - 240, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("AI Accessibility Suite", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

if dragging:
    pyautogui.mouseUp()
cap.release()
cv2.destroyAllWindows()
