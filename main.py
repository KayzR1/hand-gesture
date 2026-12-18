import cv2
import time
import math
import subprocess
from collections import deque

import numpy as np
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

# Face recognition
FACE_DETECTOR = "face_detection_yunet_2023mar.onnx"
FACE_RECOGNIZER = "face_recognition_sface_2021dec.onnx"
FACE_MATCH = 0.40        # cosine similarity needed to count as you (OpenCV suggests 0.363)
FACE_CHECK_EVERY = 1.0   # seconds between face checks
FACE_TIMEOUT = 3.0       # lock if your face hasn't been confirmed for this long
WRIST_MATCH = 0.08       # how close a hand's wrist must be to your body's wrist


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


def face_score(frame, face, recognizer, me):
    """Best similarity between this face and any of your enrolled samples."""
    feature = recognizer.feature(recognizer.alignCrop(frame, face))
    return max(recognizer.match(feature, me[i:i + 1], cv2.FaceRecognizerSF_FR_COSINE)
               for i in range(len(me)))


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

hand_options = vision.HandLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
)
landmarker = vision.HandLandmarker.create_from_options(hand_options)

body_options = vision.PoseLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path="pose_landmarker_lite.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=4,
)
body_landmarker = vision.PoseLandmarker.create_from_options(body_options)

me = np.load("me.npy")
recognizer = cv2.FaceRecognizerSF.create(FACE_RECOGNIZER, "")
face_detector = None
start = time.time()

# Who you are in the frame
my_center = None        # normalized (x, y) of your nose
last_face_check = 0
last_confirmed = 0
my_face_box = None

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
    h, w = frame.shape[:2]
    now = time.time()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = int((now - start) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp)
    bodies = body_landmarker.detect_for_video(mp_image, timestamp)

    # 1. Every second, check faces and find yours (before anything is drawn on the frame)
    if now - last_face_check > FACE_CHECK_EVERY:
        last_face_check = now
        if face_detector is None:
            face_detector = cv2.FaceDetectorYN.create(FACE_DETECTOR, "", (w, h), 0.8)
        _, faces = face_detector.detect(frame)
        my_face_box = None
        if faces is not None:
            best = FACE_MATCH
            for face in faces:
                x, y, fw, fh = face[:4]
                center = ((x + fw / 2) / w, (y + fh / 2) / h)
                score = face_score(frame, face, recognizer, me)
                if score > best:
                    best = score
                    my_center = center
                    my_face_box = face[:4].astype(int)
                    last_confirmed = now
                elif my_center and math.hypot(center[0] - my_center[0], center[1] - my_center[1]) < 0.15:
                    # Someone who isn't you is standing where you were: lock immediately
                    my_center = None

    unlocked = my_center is not None and now - last_confirmed < FACE_TIMEOUT

    # 2. Find your body: the one whose nose is where your face is, and follow it between checks
    my_body = None
    if unlocked:
        best_d = 0.15
        for body in bodies.pose_landmarks:
            d = math.hypot(body[0].x - my_center[0], body[0].y - my_center[1])
            if d < best_d:
                best_d, my_body = d, body
        if my_body:
            my_center = (my_body[0].x, my_body[0].y)

    my_wrists = [(my_body[15].x, my_body[15].y), (my_body[16].x, my_body[16].y)] if my_body else []

    if my_face_box is not None and unlocked:
        x, y, fw, fh = my_face_box
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 0), 2)

    # 3. Only hands attached to your body get through
    for hand, handed in zip(result.hand_landmarks, result.handedness):
        mine = any(math.hypot(hand[0].x - wx, hand[0].y - wy) < WRIST_MATCH for wx, wy in my_wrists)
        color = (0, 255, 0) if mine else (120, 120, 120)
        for point in hand:
            cv2.circle(frame, (int(point.x * w), int(point.y * h)), 4, color, -1)
        if not mine:
            continue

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

    # Let go of Cmd once you stop swiping through apps, or if you're no longer recognized
    if cmd_held and (now - last_app_swipe > 1.0 or not unlocked):
        key(KEY_CMD, False, 0)
        cmd_held = False

    status = "UNLOCKED" if unlocked and my_body else "LOCKED - face not recognized"
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (0, 255, 0) if unlocked and my_body else (0, 0, 255), 2)

    cv2.imshow('Video Stream', frame)

    if cv2.waitKey(1) == ord('q'):
        break

if cmd_held:
    key(KEY_CMD, False, 0)
cap.release()
cv2.destroyAllWindows()
