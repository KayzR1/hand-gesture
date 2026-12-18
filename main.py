import cv2
import time
import math
import subprocess
from collections import deque

import Quartz
from AppKit import NSEvent
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

# Media and brightness keys
NX_PLAY, NX_NEXT, NX_PREVIOUS = 16, 17, 18
NX_BRIGHTNESS_UP, NX_BRIGHTNESS_DOWN = 2, 3

# Keyboard keys and modifiers
KEY_TAB, KEY_UP, KEY_CMD = 48, 126, 55
CMD = Quartz.kCGEventFlagMaskCommand
SHIFT = Quartz.kCGEventFlagMaskShift
CTRL = Quartz.kCGEventFlagMaskControl


def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def get_pose(hand):
    wrist = hand[0]
    size = dist(hand[0], hand[9])

    if dist(hand[4], hand[8]) / size < 0.35:
        return "pinch"

    up = []
    for tip, joint in ((8, 6), (12, 10), (16, 14), (20, 18)):
        up.append(dist(hand[tip], wrist) > dist(hand[joint], wrist) * 1.15)
    index, middle, ring, pinky = up

    if all(up):
        return "palm"
    if not any(up):
        return "fist"
    if index and middle and ring and not pinky:
        return "three"
    if index and middle and not ring and not pinky:
        return "two"
    return "other"


def media_key(code):
    for down in (True, False):
        state = 0xA if down else 0xB
        ev = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            14, (0, 0), state << 8, 0, 0, 0, 8, (code << 16) | (state << 8), -1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev.CGEvent())


def key(code, down, flags=0):
    ev = Quartz.CGEventCreateKeyboardEvent(None, code, down)
    Quartz.CGEventSetFlags(ev, flags)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def tap(code, flags=0):
    key(code, True, flags)
    key(code, False, flags)


def get_volume():
    out = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 50


def set_volume(v):
    subprocess.Popen(["osascript", "-e", f"set volume output volume {int(v)}"])


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

options = vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)
landmarker = vision.HandLandmarker.create_from_options(options)
start = time.time()

# Pose smoothing
raw_pose = {}
raw_count = {}
stable = {}
quiet_until = 0

# Play / pause
fist_start = None
fist_fired = False

# Volume
pinch_y0 = None
pinch_base = 0
last_volume = None

# Brightness
bright_y0 = None
bright_steps = 0

# Swipes
history = deque()
last_pose = None
last_swipe = 0
cmd_held = False
last_app_swipe = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = int((time.time() - start) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp)

    h, w = frame.shape[:2]
    now = time.time()

    for hand in result.hand_landmarks:
        for point in hand:
            px, py = int(point.x * w), int(point.y * h)
            cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

    for hand, handed in zip(result.hand_landmarks, result.handedness):
        label = "Left" if handed[0].category_name == "Right" else "Right"

        # Only trust a pose after it holds for 6 frames in a row
        raw = get_pose(hand)
        if raw == raw_pose.get(label):
            raw_count[label] += 1
        else:
            raw_pose[label] = raw
            raw_count[label] = 1
        if raw_count[label] >= 6:
            stable[label] = raw
        pose = stable.get(label, "other")

        # While pinching (and briefly after), block every other gesture
        if pose == "pinch":
            quiet_until = now + 0.6

        # Brightness: left-hand pinch, move up or down
        if pose == "pinch" and label == "Left":
            y = (hand[4].y + hand[8].y) / 2
            if bright_y0 is None:
                bright_y0 = y
                bright_steps = 0
            target = int((bright_y0 - y) / 0.04)
            while bright_steps < target:
                media_key(NX_BRIGHTNESS_UP)
                bright_steps += 1
            while bright_steps > target:
                media_key(NX_BRIGHTNESS_DOWN)
                bright_steps -= 1
        elif label == "Left":
            bright_y0 = None

        # Volume: right-hand pinch, move up or down
        if pose == "pinch" and label == "Right":
            y = (hand[4].y + hand[8].y) / 2
            if pinch_y0 is None:
                pinch_y0 = y
                pinch_base = get_volume()
                last_volume = pinch_base
            volume = max(0, min(100, pinch_base + (pinch_y0 - y) * 200))
            if abs(volume - last_volume) >= 2:
                set_volume(volume)
                last_volume = volume
                print(f"Volume {int(volume)}")
        elif label == "Right":
            pinch_y0 = None

        # Play / pause: hold a fist
        if pose == "fist" and now > quiet_until:
            if fist_start is None:
                fist_start = now
            elif not fist_fired and now - fist_start > 0.6:
                media_key(NX_PLAY)
                fist_fired = True
                print("Play / pause")
        elif pose != "fist":
            fist_start = None
            fist_fired = False

        # Swipes
        if pose != last_pose:
            history.clear()
            last_pose = pose

        if pose in ("palm", "two", "three") and now > quiet_until:
            history.append((now, hand[9].x, hand[9].y))
            while history and now - history[0][0] > 0.35:
                history.popleft()

            dx = history[-1][1] - history[0][1]
            dy = history[-1][2] - history[0][2]
            swipe = None
            if now - last_swipe > 0.7:
                if abs(dx) > 0.18 and abs(dx) > 2 * abs(dy):
                    swipe = "right" if dx > 0 else "left"
                elif dy < -0.18 and abs(dy) > 2 * abs(dx):
                    swipe = "up"

            if swipe:
                last_swipe = now
                history.clear()

                if pose == "palm" and swipe == "up":
                    tap(KEY_UP, CTRL)
                    print("Mission Control")
                elif pose == "palm":
                    tap(KEY_TAB, CTRL if swipe == "right" else CTRL | SHIFT)
                    print("Tab", swipe)
                elif pose == "two" and swipe != "up":
                    if not cmd_held:
                        key(KEY_CMD, True, CMD)
                        cmd_held = True
                    tap(KEY_TAB, CMD if swipe == "right" else CMD | SHIFT)
                    last_app_swipe = now
                    print("App", swipe)
                elif pose == "three" and swipe != "up":
                    media_key(NX_NEXT if swipe == "right" else NX_PREVIOUS)
                    print("Track", swipe)

        wx, wy = int(hand[0].x * w), int(hand[0].y * h)
        cv2.putText(frame, f"{label}: {pose}", (wx - 50, wy + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Let go of Cmd once you stop swiping through apps
    if cmd_held and now - last_app_swipe > 1.0:
        key(KEY_CMD, False, 0)
        cmd_held = False

    cv2.imshow('Video Stream', frame)

    if cv2.waitKey(1) == ord('q'):
        break

if cmd_held:
    key(KEY_CMD, False, 0)
cap.release()
cv2.destroyAllWindows()