# We will test both resource use and performance on the raspberry pi and macbook.
#
#   python benchmark.py                 stand in front of the camera, 100 frames
#   python benchmark.py 200             more frames
#   python benchmark.py --image me.jpg  use one saved photo instead of the camera
#
# Records:
#   - Find the values of the board/CPU, # cores, RAM, OS, Python version, and model file sizes for the models used.
#   - model loading time
#   - What are the min, max, avg, median and 95th percentile times to process a single frame for each model?
#   - Test for full pipeline time per frame and frames per second
#   - Memory (RSS) before and after running each model as well as peak memory use. Also CPU use of our process.
#   - Pi only: CPU temperature before/after and throttling flags
#
# Saves results/benchmark_<device>.txt, .json and a bar graph.
# Used only python and numpy for no excess libraries

import json
import os
import platform
import resource
import subprocess
import sys
import time

import cv2
import numpy as np

import face_stuff

image_path = None
if "--image" in sys.argv:
    image_path = sys.argv[sys.argv.index("--image") + 1]
args = [a for a in sys.argv[1:] if not a.startswith("--") and a != image_path]
how_many = int(args[0]) if args else 100
WARMUP = 5


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except FileNotFoundError:
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024 / 1024
    except ImportError:
        return float("nan")


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 / 1024 if sys.platform == "darwin" else peak / 1024


def pi_temp():
    out = run(["vcgencmd", "measure_temp"])
    return float(out.split("=")[1].split("'")[0]) if "=" in out else None


def specs():
    s = {"hostname": platform.node(), "machine": platform.machine(),
         "os": platform.platform(), "python": platform.python_version(),
         "cpu_cores": os.cpu_count(), "opencv": cv2.__version__, "numpy": np.__version__}
    try:
        import mediapipe
        s["mediapipe"] = mediapipe.__version__
    except Exception:
        pass
    if os.path.exists("/proc/device-tree/model"):
        s["board"] = open("/proc/device-tree/model").read().strip("\x00\n")
    if os.path.exists("/proc/meminfo"):
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                s["ram_gb"] = round(int(line.split()[1]) / 1024 / 1024, 2)
        cpu = run(["lscpu"])
        for line in cpu.splitlines():
            if line.startswith("Model name"):
                s["cpu"] = line.split(":", 1)[1].strip()
            if line.startswith("CPU max MHz"):
                s["cpu_max_mhz"] = float(line.split(":", 1)[1])
        clock = run(["vcgencmd", "measure_clock", "arm"])
        if "=" in clock:
            s["arm_clock_mhz"] = round(int(clock.split("=")[1]) / 1e6)
    elif sys.platform == "darwin":
        s["cpu"] = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        mem = run(["sysctl", "-n", "hw.memsize"])
        if mem:
            s["ram_gb"] = round(int(mem) / 1024 ** 3, 2)
    s["model_sizes_mb"] = {f: round(os.path.getsize(os.path.join("models", f)) / 1e6, 2)
                           for f in sorted(os.listdir("models"))}
    return s


def stats(times):
    if len(times) == 0:
        return None
    ms = np.array(times) * 1000
    return {"n": len(ms), "mean": round(float(ms.mean()), 1), "std": round(float(ms.std()), 1),
            "median": round(float(np.median(ms)), 1), "p95": round(float(np.percentile(ms, 95)), 1),
            "min": round(float(ms.min()), 1), "max": round(float(ms.max()), 1)}


info = specs()
temp_start = pi_temp()
rss_start = rss_mb()

t = time.time()
face_stuff.load_face_models()
face_stuff.load_mediapipe_models()
load_time = time.time() - t
rss_loaded = rss_mb()
print("models loaded in %.2f s, memory %.0f MB" % (load_time, rss_loaded))

if image_path:
    still = cv2.imread(image_path)
    if still is None:
        sys.exit("can't read " + image_path)
    cam = None
else:
    cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)

times = {"person": [], "face": [], "embedding": [], "blink": [], "pipeline": []}
faces_seen = 0
cpu_start = time.process_time()
wall_start = time.time()
mem_samples = []

print("testing", how_many, "frames, stay in front of the camera...")
for i in range(how_many + WARMUP):
    if cam is not None:
        ret, frame = cam.read()
        if not ret:
            print("camera problem")
            break
    else:
        frame = still.copy()

    t0 = time.perf_counter()
    face_stuff.detect_objects(frame)
    t1 = time.perf_counter()
    faces = face_stuff.find_faces(frame)
    t2 = time.perf_counter()
    t_emb = t_blink = None
    if len(faces) > 0:
        face_stuff.get_embedding(frame, face_stuff.biggest_face(faces))
        t3 = time.perf_counter()
        face_stuff.blink_score(frame)
        t4 = time.perf_counter()
        t_emb, t_blink = t3 - t2, t4 - t3
    t_end = time.perf_counter()

    if i < WARMUP:
        continue
    times["person"].append(t1 - t0)
    times["face"].append(t2 - t1)
    if t_emb is not None:
        faces_seen += 1
        times["embedding"].append(t_emb)
        times["blink"].append(t_blink)
    times["pipeline"].append(t_end - t0)
    if i % 10 == 0:
        mem_samples.append(rss_mb())

wall = time.time() - wall_start
cpu = time.process_time() - cpu_start
if cam is not None:
    cam.release()

result = {
    "specs": info,
    "frames": len(times["pipeline"]),
    "frames_with_face": faces_seen,
    "model_load_s": round(load_time, 2),
    "latency_ms": {k: stats(v) for k, v in times.items()},
    "fps_full_pipeline": round(1000 / stats(times["pipeline"])["mean"], 2) if times["pipeline"] else None,
    "memory_mb": {"before_models": round(rss_start, 1), "after_models": round(rss_loaded, 1),
                  "avg_while_running": round(float(np.nanmean(mem_samples)), 1) if mem_samples else None,
                  "peak": round(peak_rss_mb(), 1)},
    "cpu_percent_of_one_core": round(cpu / wall * 100, 1) if wall > 0 else None,
}
if temp_start is not None:
    result["temp_c"] = {"start": temp_start, "end": pi_temp()}
    result["throttled"] = run(["vcgencmd", "get_throttled"])

L = []
L.append("device: %s (%s)" % (info.get("board", info.get("cpu", "")), info["machine"]))
L.append("cpu: %s, %s cores, RAM %s GB" % (info.get("cpu", "?"), info["cpu_cores"], info.get("ram_gb", "?")))
L.append("python %s, opencv %s, mediapipe %s, numpy %s"
         % (info["python"], info["opencv"], info.get("mediapipe", "?"), info["numpy"]))
L.append("frames: %d (%d with a face), model loading %.2f s" % (result["frames"], faces_seen, load_time))
L.append("")
L.append("latency (ms)       mean    std  median    p95    max")
for k in ["person", "face", "embedding", "blink", "pipeline"]:
    s = result["latency_ms"][k]
    if s:
        L.append("%-16s %6.1f %6.1f %7.1f %6.1f %6.1f" % (k, s["mean"], s["std"], s["median"], s["p95"], s["max"]))
L.append("full pipeline: about %s frames/sec" % result["fps_full_pipeline"])
L.append("")
mm = result["memory_mb"]
L.append("memory (MB): before models %s, after loading %s, while running %s, peak %s"
         % (mm["before_models"], mm["after_models"], mm["avg_while_running"], mm["peak"]))
L.append("CPU use: %s%% of one core" % result["cpu_percent_of_one_core"])
if "temp_c" in result:
    L.append("temperature: %s C -> %s C, throttled: %s" % (result["temp_c"]["start"], result["temp_c"]["end"], result["throttled"]))
L.append("model files (MB): " + ", ".join("%s %s" % (k, v) for k, v in info["model_sizes_mb"].items()))
report = "\n".join(L)
print("\n" + report)

os.makedirs("results", exist_ok=True)
name = platform.node().split(".")[0]
with open("results/benchmark_%s.txt" % name, "w") as f:
    f.write(report + "\n")
with open("results/benchmark_%s.json" % name, "w") as f:
    json.dump(result, f, indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parts = [k for k in ["person", "face", "embedding", "blink"] if result["latency_ms"][k]]
means = [result["latency_ms"][k]["mean"] for k in parts]
stds = [result["latency_ms"][k]["std"] for k in parts]
plt.figure(figsize=(5, 3.2))
plt.bar(["EfficientDet\n(person)", "YuNet\n(face)", "SFace\n(embedding)", "Face Landmarker\n(blink)"][:len(parts)],
        means, yerr=stds, capsize=4)
plt.ylabel("ms per frame")
plt.title("Latency per model on " + info.get("board", name))
plt.tight_layout()
plt.savefig("results/benchmark_%s.png" % name, dpi=200)
print("\nsaved results/benchmark_%s.txt, .json, .png" % name)
