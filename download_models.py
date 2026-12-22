# Downloads the 4 pretrained models to the models directory (run once).
import os
import urllib.request

models = [
    "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
]

os.makedirs("models", exist_ok=True)
for url in models:
    filename = "models/" + url.split("/")[-1]
    if os.path.exists(filename):
        print("already have", filename)
    else:
        print("downloading", filename)
        urllib.request.urlretrieve(url, filename)
print("done")
