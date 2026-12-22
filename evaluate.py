# Face recognition accuracy test (YuNet + SFace + our 0.363 threshold).
#
# Needs test photos that are DIFFERENT from the enrollment photos:
#   test_photos/Ojas/     test_photos/Munir/     (enrolled people)
#   test_photos/unknown/  faces of people that are not enrolled (such as friends or faces in a dataset).
# All folders other than enrolled faces are considered “unknown.”
# (take them with: python take_photos.py Ojas test_photos 30)
#
# What it measures:
#   - Accuracy is checked based on labels of Ojas, Munir and unknown.
#   - False accept rate (FAR) is people outside the household that were wrongly identified.
#   - FRR = false reject rate: household members called "unknown"
#   - misidentification: Ojas called Munir (or the other way)
#   - Create a ROC curve, calculate the AUC and the EER (where FAR = FRR) for all thresholds.
#   - confusion matrix
#   - 95% confidence intervals (Wilson) since our test set is small
#
# Saves everything in results/: accuracy_report.txt, accuracy.json, scores.csv and 4 graphs.

import csv
import json
import math
import os
import pickle
import sys

import cv2
import numpy as np

import face_stuff

THRESHOLD = 0.363

exclude = []
if "--exclude" in sys.argv:
    exclude = [sys.argv[sys.argv.index("--exclude") + 1]]
nums = [a for a in sys.argv[1:] if a.replace(".", "", 1).isdigit()]
if nums:
    THRESHOLD = float(nums[0])


def wilson(k, n):
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, mid - half) * 100, min(1.0, mid + half) * 100)


face_stuff.load_face_models()
with open("data/known_faces.pkl", "rb") as f:
    known_people = pickle.load(f)
for n in exclude:
    known_people.pop(n, None)
names = sorted(known_people.keys())
if len(names) == 0:
    sys.exit("nobody enrolled (run enroll.py first)")
print("enrolled:", names)

rows = []
no_face = 0
for folder_name in sorted(os.listdir("test_photos")):
    folder = os.path.join("test_photos", folder_name)
    if not os.path.isdir(folder):
        continue
    true_label = folder_name if folder_name in known_people else "unknown"
    for file in sorted(os.listdir(folder)):
        img = cv2.imread(os.path.join(folder, file))
        if img is None:
            continue
        faces = face_stuff.find_faces(img)
        if len(faces) == 0:
            no_face += 1
            continue
        emb = face_stuff.get_embedding(img, face_stuff.biggest_face(faces))
        per_person = {}
        for n in names:
            per_person[n] = max(face_stuff.compare(emb, e) for e in known_people[n])
        best_name = max(per_person, key=per_person.get)
        rows.append({"file": os.path.join(folder_name, file), "true": true_label,
                     "best_name": best_name, "best_score": per_person[best_name],
                     **{"score_" + n: per_person[n] for n in names}})

total_imgs = len(rows) + no_face
print("tested", len(rows), "photos (" + str(no_face) + " had no face found)")
if len(rows) == 0:
    sys.exit("no test photos with faces found in test_photos/")


def predict(row, t):
    return row["best_name"] if row["best_score"] >= t else "unknown"


def metrics(t):
    known_rows = [r for r in rows if r["true"] != "unknown"]
    unknown_rows = [r for r in rows if r["true"] == "unknown"]
    correct = sum(1 for r in rows if predict(r, t) == r["true"])
    false_accept = sum(1 for r in unknown_rows if predict(r, t) != "unknown")
    false_reject = sum(1 for r in known_rows if predict(r, t) == "unknown")
    wrong_person = sum(1 for r in known_rows if predict(r, t) not in ("unknown", r["true"]))
    return {
        "correct": correct, "n": len(rows),
        "false_accept": false_accept, "n_unknown": len(unknown_rows),
        "false_reject": false_reject, "n_known": len(known_rows),
        "wrong_person": wrong_person,
    }


m = metrics(THRESHOLD)
acc = m["correct"] / m["n"] * 100
far = m["false_accept"] / m["n_unknown"] * 100 if m["n_unknown"] else float("nan")
frr = m["false_reject"] / m["n_known"] * 100 if m["n_known"] else float("nan")
mis = m["wrong_person"] / m["n_known"] * 100 if m["n_known"] else float("nan")

labels = names + ["unknown"]
conf = np.zeros((len(labels), len(labels)), dtype=int)
for r in rows:
    conf[labels.index(r["true"]), labels.index(predict(r, THRESHOLD))] += 1

genuine = []
impostor = []
for r in rows:
    for n in names:
        s = r["score_" + n]
        if r["true"] == n:
            genuine.append(s)
        else:
            impostor.append(s)
genuine = np.array(genuine)
impostor = np.array(impostor)

ts = np.linspace(-0.2, 1.0, 601)
roc_far = np.array([(impostor >= t).mean() if len(impostor) else 0 for t in ts])
roc_tar = np.array([(genuine >= t).mean() if len(genuine) else 0 for t in ts])
order = np.argsort(roc_far)
trapz = getattr(np, "trapezoid", None) or np.trapz
auc = float(trapz(roc_tar[order], roc_far[order])) if len(genuine) and len(impostor) else float("nan")
frr_curve = 1 - roc_tar
eer_i = int(np.argmin(np.abs(roc_far - frr_curve)))
eer = float((roc_far[eer_i] + frr_curve[eer_i]) / 2 * 100)
eer_t = float(ts[eer_i])

sweep = np.round(np.arange(0.20, 0.701, 0.01), 2)
sweep_acc = [metrics(t)["correct"] / len(rows) * 100 for t in sweep]
best_t = float(sweep[int(np.argmax(sweep_acc))])

lines = []
lines.append("Face recognition accuracy (YuNet + SFace, cosine similarity)")
lines.append("enrolled people: " + ", ".join(names) +
             " (" + ", ".join(str(len(known_people[n])) for n in names) + " enrollment embeddings)")
lines.append("test photos: %d with a face (%d known, %d unknown), %d with no face found (%.1f%% failure to detect)"
             % (len(rows), m["n_known"], m["n_unknown"], no_face, no_face / total_imgs * 100))
lines.append("")
lines.append("at threshold %.3f:" % THRESHOLD)
lo, hi = wilson(m["correct"], m["n"])
lines.append("  accuracy            %5.1f%%  (%d/%d)   95%% CI %.1f-%.1f%%" % (acc, m["correct"], m["n"], lo, hi))
if m["n_unknown"]:
    lo, hi = wilson(m["false_accept"], m["n_unknown"])
    lines.append("  FAR (stranger in)   %5.1f%%  (%d/%d)   95%% CI %.1f-%.1f%%" % (far, m["false_accept"], m["n_unknown"], lo, hi))
if m["n_known"]:
    lo, hi = wilson(m["false_reject"], m["n_known"])
    lines.append("  FRR (family out)    %5.1f%%  (%d/%d)   95%% CI %.1f-%.1f%%" % (frr, m["false_reject"], m["n_known"], lo, hi))
    lines.append("  wrong person        %5.1f%%  (%d/%d)" % (mis, m["wrong_person"], m["n_known"]))
lines.append("")
lines.append("ROC AUC: %.4f   EER: %.1f%% at threshold %.3f" % (auc, eer, eer_t))
lines.append("best accuracy on this test set: %.1f%% at threshold %.2f" % (max(sweep_acc), best_t))
lines.append("genuine scores: mean %.3f, min %.3f   impostor scores: mean %.3f, max %.3f"
             % (genuine.mean() if len(genuine) else 0, genuine.min() if len(genuine) else 0,
                impostor.mean() if len(impostor) else 0, impostor.max() if len(impostor) else 0))
lines.append("")
lines.append("confusion matrix (rows = true, columns = predicted):")
lines.append("".ljust(10) + "".join(l.ljust(10) for l in labels))
for i, l in enumerate(labels):
    lines.append(l.ljust(10) + "".join(str(v).ljust(10) for v in conf[i]))
report = "\n".join(lines)
print("\n" + report)

suffix = ("_without_" + exclude[0]) if exclude else ""
os.makedirs("results", exist_ok=True)
with open("results/accuracy_report%s.txt" % suffix, "w") as f:
    f.write(report + "\n")
with open("results/accuracy%s.json" % suffix, "w") as f:
    json.dump({"threshold": THRESHOLD, "accuracy": acc, "far": far, "frr": frr, "misidentification": mis,
               "auc": auc, "eer": eer, "eer_threshold": eer_t, "best_threshold": best_t,
               "counts": m, "no_face": no_face, "labels": labels, "confusion": conf.tolist()}, f, indent=2)
with open("results/scores%s.csv" % suffix, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(4.5, 4))
plt.plot(roc_far * 100, roc_tar * 100)
plt.plot([0, 100], [0, 100], color="lightgray", linestyle=":")
plt.xlabel("false accept rate (%)")
plt.ylabel("true accept rate (%)")
plt.title("ROC (AUC = %.3f)" % auc)
plt.tight_layout()
plt.savefig("results/roc%s.png" % suffix, dpi=200)
plt.close()

plt.figure(figsize=(5, 3.5))
bins = np.linspace(-0.2, 1.0, 49)
plt.hist(impostor, bins=bins, alpha=0.6, label="different person")
plt.hist(genuine, bins=bins, alpha=0.6, label="same person")
plt.axvline(THRESHOLD, color="black", linestyle="--", label="threshold %.3f" % THRESHOLD)
plt.xlabel("cosine similarity")
plt.ylabel("count")
plt.legend()
plt.tight_layout()
plt.savefig("results/score_histogram%s.png" % suffix, dpi=200)
plt.close()

plt.figure(figsize=(5, 3.5))
sweep_far = [metrics(t)["false_accept"] / max(1, metrics(t)["n_unknown"]) * 100 for t in sweep]
sweep_frr = [metrics(t)["false_reject"] / max(1, metrics(t)["n_known"]) * 100 for t in sweep]
plt.plot(sweep, sweep_acc, label="accuracy")
plt.plot(sweep, sweep_far, label="FAR")
plt.plot(sweep, sweep_frr, label="FRR")
plt.axvline(THRESHOLD, color="gray", linestyle="--")
plt.xlabel("similarity threshold")
plt.ylabel("%")
plt.legend()
plt.tight_layout()
plt.savefig("results/threshold_graph%s.png" % suffix, dpi=200)
plt.close()

plt.figure(figsize=(4, 3.5))
plt.imshow(conf, cmap="Greens")
plt.xticks(range(len(labels)), labels)
plt.yticks(range(len(labels)), labels)
plt.xlabel("predicted")
plt.ylabel("true")
for i in range(len(labels)):
    for j in range(len(labels)):
        plt.text(j, i, str(conf[i, j]), ha="center", va="center",
                 color="white" if conf[i, j] > conf.max() / 2 else "black")
plt.tight_layout()
plt.savefig("results/confusion_matrix%s.png" % suffix, dpi=200)
plt.close()

print("\nsaved in results/: accuracy_report, accuracy.json, scores.csv and 4 graphs" + (" (files end in " + suffix + ")" if suffix else ""))
