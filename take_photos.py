"""
Takes photos of one person for enrollment or for testing.

python take_photos.py Ojas                  -> 10 photos in photos/Ojas
python take_photos.py Ojas test_photos 20   -> 20 photos in test_photos/Ojas
python take_photos.py unknown test_photos 20  (friends who are NOT enrolled)

add --headless at the end when running on the Pi over ssh
Slightly move your head in each photo.
"""
import cv2
import os
import sys
import time

import face_stuff

args = [a for a in sys.argv[1:] if a != "--headless"]
headless = "--headless" in sys.argv

if len(args) == 0:
    print("usage: python take_photos.py NAME [folder] [how many]")
    sys.exit()

name = args[0]
folder = "photos"
how_many = 10
if len(args) > 1:
    folder = args[1]
if len(args) > 2:
    how_many = int(args[2])

save_to = os.path.join(folder, name)
os.makedirs(save_to, exist_ok=True)
already = len(os.listdir(save_to))

face_stuff.load_face_models()
cam = cv2.VideoCapture(0)

print("taking", how_many, "photos of", name, "- starting in 3 seconds")
time.sleep(3)

count = 0
last_photo = 0
while count < how_many:
    ret, frame = cam.read()
    if not ret:
        break
    faces = face_stuff.find_faces(frame)

    if len(faces) == 1 and time.time() - last_photo > 1:
        filename = os.path.join(save_to, name + "_" + str(already + count) + ".jpg")
        cv2.imwrite(filename, frame)
        count += 1
        last_photo = time.time()
        print("saved", filename)

    if not headless:
        for f in faces:
            cv2.rectangle(frame, (int(f[0]), int(f[1])), (int(f[0] + f[2]), int(f[1] + f[3])), (0, 255, 0), 2)
        cv2.putText(frame, str(count) + "/" + str(how_many), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("taking photos", frame)
        cv2.waitKey(1)

cam.release()
cv2.destroyAllWindows()
print("done!")
