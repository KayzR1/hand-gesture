import cv2
import time
import math
import Quartz
from AppKit import NSEvent
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import subprocess

NX_PLAY, NX_NEXT, NX_PREVIOUS = 16, 17, 18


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

def get_volume():
    out = subprocess.run(["osascript", "-e", "output volume of (get volume settings)"],
                         capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else 50

def set_volume(v):
    # Popen doesn't wait, so the camera doesn't freeze while volume changes
    subprocess.Popen(["osascript", "-e", f"set volume output volume {int(v)}"])

def media_key(key):
    for down in (True, False):
        state = 0xA if down else 0xB
        ev = NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
            14, (0, 0), state << 8, 0, 0, 0, 8, (key << 16) | (state << 8), -1)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev.CGEvent())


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

fist_start = None
fist_fired = False
pinch_y0 = None
pinch_base = 0
last_volume = None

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

    for hand in result.hand_landmarks:
        for point in hand:
            px, py = int(point.x * w), int(point.y * h)
            cv2.circle(frame, (px, py), 4, (0, 255, 0), -1)

    # The pose loop
    for hand, handed in zip(result.hand_landmarks, result.handedness):
        label = "Left" if handed[0].category_name == "Right" else "Right"
        pose = get_pose(hand)

        if pose == "pinch" and label == "Right":
            y = (hand[4].y + hand[8].y) / 2      # midpoint of thumb and index tips
            if pinch_y0 is None:                  # pinch just started
                pinch_y0 = y
                pinch_base = get_volume()
                last_volume = pinch_base
            moved = pinch_y0 - y                  # up = positive
            volume = max(0, min(100, pinch_base + moved * 200))
            if abs(volume - last_volume) >= 2:    # skip tiny changes
                set_volume(volume)
                last_volume = volume
                print(f"Volume {int(volume)}")
        elif label == "Right":
            pinch_y0 = None

        if pose == "fist":
            if fist_start is None:
                fist_start = time.time()
            elif not fist_fired and time.time() - fist_start > 0.6:
                media_key(NX_PLAY)
                fist_fired = True
                print("Play / pause")
        else:
            fist_start = None
            fist_fired = False

        wx, wy = int(hand[0].x * w), int(hand[0].y * h)
        cv2.putText(frame, f"{label}: {pose}", (wx - 50, wy + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Video Stream', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()