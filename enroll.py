# Enrollment - goes through photos/<name>/ for each person and saves their face embeddings.
# SFace is already trained, so no further training is needed. We only save 128 numbers.
# for each photo (not the photos themselves) in data/known_faces.pkl
#
# To add someone new: python take_photos.py Name, then run this again.

import cv2
import os
import pickle

import face_stuff

face_stuff.load_face_models()

known_people = {}

for name in os.listdir("photos"):
    person_folder = os.path.join("photos", name)
    if not os.path.isdir(person_folder):
        continue
    known_people[name] = []

    for file in os.listdir(person_folder):
        img = cv2.imread(os.path.join(person_folder, file))
        if img is None:
            continue
        faces = face_stuff.find_faces(img)
        if len(faces) == 0:
            print("  couldn't find a face in", file)
            continue
        face = face_stuff.biggest_face(faces)
        known_people[name].append(face_stuff.get_embedding(img, face))

    print(name + ": " + str(len(known_people[name])) + " photos used")

os.makedirs("data", exist_ok=True)
with open("data/known_faces.pkl", "wb") as f:
    pickle.dump(known_people, f)
print("saved to data/known_faces.pkl")
