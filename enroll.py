"""
Run once to teach the controller your face.
Look at the camera and slowly turn your head a little left, right, up and down.
It captures 15 samples automatically and saves them to me.npy (keep that file out of git).
"""
import time

import cv2
import numpy as np

DETECTOR = "face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface_2021dec.onnx"
SAMPLES = 15

cap = cv2.VideoCapture(0)
recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER, "")
detector = None
features = []
last_capture = 0

print("Look at the camera and move your head slightly. Press q to cancel.")

while len(features) < SAMPLES:
    ok, frame = cap.read()
    if not ok:
        print("Camera not available.")
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    if detector is None:
        detector = cv2.FaceDetectorYN.create(DETECTOR, "", (w, h), 0.8)

    _, faces = detector.detect(frame)
    view = frame.copy()

    if faces is not None and len(faces) == 1:
        x, y, fw, fh = faces[0][:4].astype(int)
        cv2.rectangle(view, (x, y), (x + fw, y + fh), (0, 255, 0), 2)
        # One sample every 0.3 s so the samples cover different angles
        if time.time() - last_capture > 0.3:
            aligned = recognizer.alignCrop(frame, faces[0])
            features.append(recognizer.feature(aligned))
            last_capture = time.time()
        message = f"Captured {len(features)}/{SAMPLES}"
    elif faces is not None and len(faces) > 1:
        message = "Only one face in frame, please"
    else:
        message = "No face found"

    cv2.putText(view, message, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Enroll", view)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if len(features) == SAMPLES:
    np.save("me.npy", np.vstack(features))
    print("Saved your face to me.npy")
else:
    print("Enrollment cancelled, nothing saved.")