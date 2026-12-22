# Smart-Offline-Doorbell-with-Blink-Check

This project is by Ojas Singhvi and Munir Safwan for EC-ENG 535/635. You can view our proposal here: [Intelligent-Offline-Smart-Doorbell](https://github.com/Ojas422/Intelligent-Offline-Smart-Doorbell)

We used a Raspberry Pi 4 with a Logitech C270 USB webcam to take video of visitors. The doorbell locally processes the video to recognize people in front of it and displays alerts on a webpage hosted on the local network. No video is uploaded to the cloud.

The system performs facial recognition and checks for a ‘blink’ to counter spoofing attacks. Facial recognition is known to be bypassed by using a photo of a person. After recognition, the device waits for 4 seconds to observe if the person’s eyes are open or closed. If no blink is observed within those 4 seconds, the device will flag this as a spoofing attempt.

## How it works

```
camera -> motion? -> person detector -> find face -> face embedding -> known or unknown?
                     (EfficientDet-Lite0)  (YuNet)      (SFace)              |
                                                         known -> blink check -> LIVE / SPOOF?
                                                         unknown -> "Unknown visitor" (or "Pizza delivery!")
                                                                          |
                                                       snapshot + events/log.txt -> web page
```

Models (all pretrained, we didn't train anything):

- EfficientDet-Lite0 (TensorFlow Lite, int8) – Google MediaPipe – for detection of people (and pizzas!)
- YuNet - OpenCV Zoo - finds faces
- SFace – OpenCV Zoo – outputs 128 float values (face vector)
- Face Landmarker – Google MediaPipe – measures eye state (open/closed)

## Key numbers

- A face counts as a known person if similarity to a saved face is >= 0.363 (default for SFace).
- For eye state: Eye score should change from below 0.2 to above 0.45 in 4 seconds to be counted as a blink.
- Adding a person requires taking 10 photos. Only 128 numbers per photo are saved, not actual photos.
- To prevent false alarms, unknown faces are ignored unless they are detected in 3 consecutive frames. An alert will only be triggered once every 15 seconds.
- Image resolution is 640x480. Faces smaller than 60 pixels are ignored.
- Total model size is 47 MB (for all 4 models).

## Files

- face_stuff.py - helper functions for the models
- doorbell.py - the main program
- webpage.py - web page for the phone
- take_photos.py - take photos of someone
- enroll.py - save the face embeddings of everyone in photos/
- evaluate.py – recognition rate evaluation (accuracy, FAR, FRR, ROC/AUC, EER, confusion matrix)
- benchmark.py - device specs, time per model, memory, CPU, temperature
- download_models.py - downloads the 4 pretrained models
- results/ - measurement results used in our report

## Setup

Laptop:

```
git clone https://github.com/Ojas422/Smart-Offline-Doorbell-with-Blink-Check.git
cd Smart-Offline-Doorbell-with-Blink-Check
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

While on the Pi, the WiFi was dropping out and making it difficult to download any files.
Because of this, we had to download various dependencies on a different computer, then copy them to the Pi’s SD card and install them from there using:

```
pip install --no-index --find-links /boot/firmware/<folder> -r requirements.txt
```

## Running

```
python take_photos.py Ojas --headless
python take_photos.py Munir --headless
python enroll.py
python webpage.py &                  # web page in the background
python doorbell.py --headless
```

Then open http://<pi ip>:5000 on a phone/laptop on the same wifi (`hostname -I` on the Pi shows the ip).
Over ssh you can also forward the page: ssh -L 5000:localhost:5000 user@pi and open http://localhost:5000.

## Measurements (for the report)

```
# face recognition accuracy - test photos must be different from the enrollment photos
python take_photos.py Ojas test_photos 30
python take_photos.py Munir test_photos 30
python evaluate.py
python evaluate.py --exclude Munir                # Munir counts as a stranger -> false accepts

# speed + memory + CPU + specs (run on the Pi and on the laptop)
python benchmark.py 100
```

The files will be saved in results/. Add the --headless option if running on the Pi via ssh.

## Our results (in results/)

- accuracy_report.txt – Out of 56 photos of the two of us, face recognition was 82.1% accurate (61.5% with the lights off, 100% with the lights on).
  ROC AUC score was 0.98. There were no false positives.
- accuracy_report_without_Munir.txt - Munir treated as a stranger: 0/30 false accepts
- scores.csv, scores_without_Munir.csv – Face recognition scores of the photos (15-29 with the lights off, 0-14 with lights on).
- benchmark_smartbell.txt – Running on a Raspberry Pi 4 with 8GB RAM, frame processing time was 401 ms, peak memory 348 MB,
  using roughly 2 cores, operating temperature 45.7 - 59.4 C with no throttling (copied from the Pi’s screen).
- benchmark_MacBook-Pro.txt – On a MacBook Pro M4 Pro processing time was 21 ms.
- demo_day_log.txt - events logged during the in-class demo (snapshots not included)

Photos, face embeddings and snapshots are saved locally, therefore excluded in .gitignore; only results are shared in this repository.
