# Offline smart doorbell - main program
#
# run on the laptop:      python doorbell.py
# run on the Pi (ssh):    python doorbell.py --headless
#   (and run "python webpage.py" in a second terminal to see it on your phone)
#
# Steps for every frame:
#   1. Check if any motion has occurred. If nothing has moved, skip running the models to save CPU.
#   2. person detector -> is there a person? (also looks for pizza)
#   3. find the face and turn it into an embedding
#   4. compare with the saved embeddings of Ojas/Munir -> known or unknown
#   5. If you have a known person, make them blink. Only live humans blink; photos don’t (helps prevent spoofing).
#   6. alert: save a snapshot + write it to events/log.txt

import cv2
import numpy as np
import os
import pickle
import sys
import time
from datetime import datetime

import face_stuff

MATCH_THRESHOLD = 0.363
MOTION_PIXELS = 200
STAY_AWAKE = 5
BLINK_TIME = 4
ALERT_COOLDOWN = 15
LIVENESS_ON = True

headless = "--headless" in sys.argv

os.makedirs("events", exist_ok=True)

print("loading models...")
face_stuff.load_face_models()
face_stuff.load_mediapipe_models()

if not os.path.exists("data/known_faces.pkl"):
    print("No known faces yet! Run take_photos.py and enroll.py first")
    known_people = {}
else:
    with open("data/known_faces.pkl", "rb") as f:
        known_people = pickle.load(f)
print("known people:", list(known_people.keys()))

last_alert_times = {}


def alert(message, frame):
    now = time.time()
    if message in last_alert_times and now - last_alert_times[message] < ALERT_COOLDOWN:
        return
    last_alert_times[message] = now

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    snap_name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
    cv2.imwrite("events/" + snap_name, frame)
    with open("events/log.txt", "a") as f:
        f.write(stamp + " | " + message + " | " + snap_name + "\n")
    print("ALERT:", stamp, message)


cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

last_gray = None
last_motion = 0
unknown_count = 0

checking_name = None
check_start = 0
last_seen_known = 0
eyes_were_open = False
blinked = False

frame_count = 0
loop_times = []

print("doorbell running! (ctrl+c to stop)")
while True:
    ret, frame = cam.read()
    if not ret:
        print("camera problem")
        break
    start = time.time()
    now = time.time()
    display = frame.copy()

    gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if last_gray is not None:
        diff = cv2.absdiff(gray, last_gray)
        changed = np.sum(diff > 25)
        if changed > MOTION_PIXELS:
            last_motion = now
    last_gray = gray

    if now - last_motion > STAY_AWAKE:
        status = "sleeping (no motion)"
        color = (255, 150, 0)
    else:
        objects = face_stuff.detect_objects(frame)
        people = []
        has_pizza = False
        for obj in objects:
            if obj[0] == "person" and obj[1] > 0.45:
                people.append(obj)
            if obj[0] == "pizza":
                has_pizza = True
            x, y, w, h = obj[2]
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 150, 0), 1)
            cv2.putText(display, obj[0], (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 150, 0), 1)

        if len(people) == 0:
            status = "no one at the door"
            color = (255, 255, 255)
        else:
            faces = face_stuff.find_faces(frame)
            if len(faces) == 0:
                status = "person, but can't see face"
                color = (255, 255, 255)
            else:
                face = face_stuff.biggest_face(faces)
                emb = face_stuff.get_embedding(frame, face)
                name, score = face_stuff.who_is_it(emb, known_people, MATCH_THRESHOLD)

                if name is None:
                    unknown_count += 1
                    status = "Unknown (" + str(round(score, 2)) + ")"
                    color = (0, 0, 255)
                    if unknown_count >= 3:
                        if has_pizza:
                            alert("Pizza delivery!", frame)
                        else:
                            alert("Unknown visitor", frame)
                elif not LIVENESS_ON:
                    unknown_count = 0
                    status = name + " (" + str(round(score, 2)) + ")"
                    color = (0, 200, 0)
                    alert("Known: " + name, frame)
                else:
                    unknown_count = 0
                    if name != checking_name or now - last_seen_known > 2:
                        checking_name = name
                        check_start = now
                        eyes_were_open = False
                        blinked = False
                    last_seen_known = now

                    if not blinked:
                        b = face_stuff.blink_score(frame)
                        if b is not None:
                            if b < 0.2:
                                eyes_were_open = True
                            if eyes_were_open and b > 0.45:
                                blinked = True

                    if blinked:
                        status = name + " - LIVE"
                        color = (0, 200, 0)
                        alert("Known: " + name + " (live)", frame)
                    elif now - check_start > BLINK_TIME:
                        status = name + "?? NO BLINK - SPOOF?"
                        color = (0, 0, 255)
                        alert("Possible spoof: looks like " + name + " but never blinked", frame)
                    else:
                        status = name + " - blink to verify..."
                        color = (0, 220, 255)

                x, y, w, h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)

    cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imwrite("events/latest_tmp.jpg", display)
    os.replace("events/latest_tmp.jpg", "events/latest.jpg")

    loop_times.append(time.time() - start)
    frame_count += 1
    if frame_count % 30 == 0:
        avg = sum(loop_times) / len(loop_times)
        print("avg time per frame: " + str(round(avg * 1000)) + " ms")
        loop_times = []

    if not headless:
        cv2.imshow("doorbell", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cam.release()
cv2.destroyAllWindows()
