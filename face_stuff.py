# Helper functions for all the models we use.
# - YuNet is used for face detection, and SFace is used for face recognition, both from OpenCV model zoo.
# - EfficientDet-Lite0 (person/object detection) and Face Landmarker (blinks) are from Google MediaPipe
# Since they are already trained, we just load them to use.

import cv2
import numpy as np

face_detector = None
face_recognizer = None
object_detector = None
landmarker = None


def load_face_models():
    global face_detector, face_recognizer
    face_detector = cv2.FaceDetectorYN.create("models/face_detection_yunet_2023mar.onnx", "", (320, 320), 0.8)
    face_recognizer = cv2.FaceRecognizerSF.create("models/face_recognition_sface_2021dec.onnx", "")


def load_mediapipe_models():
    global object_detector, landmarker
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.ObjectDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path="models/efficientdet_lite0.tflite"),
        score_threshold=0.4,
        max_results=10)
    object_detector = vision.ObjectDetector.create_from_options(options)

    options2 = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path="models/face_landmarker.task"),
        output_face_blendshapes=True,
        num_faces=1)
    landmarker = vision.FaceLandmarker.create_from_options(options2)


def find_faces(frame):
    h, w = frame.shape[:2]
    face_detector.setInputSize((w, h))
    _, faces = face_detector.detect(frame)
    if faces is None:
        return []
    good_faces = []
    for f in faces:
        if f[2] > 60 and f[3] > 60:
            good_faces.append(f)
    return good_faces


def biggest_face(faces):
    biggest = faces[0]
    for f in faces:
        if f[2] * f[3] > biggest[2] * biggest[3]:
            biggest = f
    return biggest


def get_embedding(frame, face):
    aligned = face_recognizer.alignCrop(frame, face)
    emb = face_recognizer.feature(aligned)
    emb = emb.flatten()
    emb = emb / np.linalg.norm(emb)
    return emb


def compare(emb1, emb2):
    return float(np.dot(emb1, emb2))


def who_is_it(emb, known_people, threshold):
    best_name = None
    best_score = 0
    for name in known_people:
        for saved_emb in known_people[name]:
            score = compare(emb, saved_emb)
            if score > best_score:
                best_score = score
                best_name = name
    if best_score < threshold:
        return None, best_score
    return best_name, best_score


def to_mediapipe_image(frame):
    import mediapipe as mp
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def detect_objects(frame):
    result = object_detector.detect(to_mediapipe_image(frame))
    found = []
    for d in result.detections:
        name = d.categories[0].category_name
        score = d.categories[0].score
        box = d.bounding_box
        found.append((name, score, (box.origin_x, box.origin_y, box.width, box.height)))
    return found


def blink_score(frame):
    result = landmarker.detect(to_mediapipe_image(frame))
    if len(result.face_blendshapes) == 0:
        return None
    left = 0
    right = 0
    for c in result.face_blendshapes[0]:
        if c.category_name == "eyeBlinkLeft":
            left = c.score
        if c.category_name == "eyeBlinkRight":
            right = c.score
    return max(left, right)
