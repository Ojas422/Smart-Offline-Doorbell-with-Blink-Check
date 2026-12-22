# We’ll build a very basic webpage to see the doorbell on a phone on the same Wi-Fi.
# Run this in a second terminal while doorbell.py is running:
#     python webpage.py
# then go to http://<ip of the pi>:5000  (hostname -I on the pi shows the ip)

import os
from flask import Flask, send_file

app = Flask(__name__)


@app.route("/")
def home():
    lines = []
    if os.path.exists("events/log.txt"):
        with open("events/log.txt") as f:
            lines = f.readlines()
    lines = lines[-15:]
    lines.reverse()

    html = "<html><head><title>Doorbell</title>"
    html += "<meta name='viewport' content='width=device-width'></head>"
    html += "<body style='font-family: Arial; max-width: 700px; margin: 10px'>"
    html += "<h2>Smart Doorbell</h2>"
    html += "<img id='cam' src='/latest.jpg' style='width: 100%'>"
    html += "<h3>Recent visitors</h3><ul>"
    if len(lines) == 0:
        html += "<li>nobody yet</li>"
    for line in lines:
        parts = line.strip().split(" | ")
        if len(parts) == 3:
            html += "<li><b>" + parts[0] + "</b> " + parts[1]
            html += " (<a href='/snap/" + parts[2] + "'>picture</a>)</li>"
    html += "</ul>"
    html += "<script>"
    html += "setInterval(function() { document.getElementById('cam').src = '/latest.jpg?' + Date.now(); }, 500);"
    html += "setTimeout(function() { location.reload(); }, 5000);"
    html += "</script></body></html>"
    return html


@app.route("/latest.jpg")
def latest():
    return send_file("events/latest.jpg")


@app.route("/snap/<name>")
def snap(name):
    if "/" in name or ".." in name:
        return "no", 404
    return send_file("events/" + name)


app.run(host="0.0.0.0", port=5000)
