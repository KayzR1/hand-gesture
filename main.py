import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import math

def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def get_pose(hand):
    wrist = hand[0]
    size = dist(hand[0], hand[9])  # wrist to middle knuckle = hand size

    # Pinch: thumb tip (4) close to index tip (8)
    if dist(hand[4], hand[8]) / size < 0.35:
        return "pinch"

    # A finger is "up" if its tip is farther from the wrist than its middle joint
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

    for hand, handed in zip(result.hand_landmarks, result.handedness):
        label = 'Left' if handed[0].category_name == 'Right' else 'Right'
        pose = get_pose(hand)
        wx, wy = int(hand[0].x * w), int(hand[0].y * h)
        cv2.putText(frame, f"{label}: {pose}", (wx - 50, wy + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Video Stream', frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()