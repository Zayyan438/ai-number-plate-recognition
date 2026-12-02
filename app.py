# AI Plate Recognition System
# Simple mobile web app: the phone camera sends frames to this server,
# the server finds the number plate (YOLO) and reads its text (RapidOCR),
# identifies the vehicle type with a second general model, saves a scan
# record, and the result is shown live on the phone.
#
# Note for this server: its virtual CPU has no AVX support, and the old
# EasyOCR reader crashed the worker on every scan. RapidOCR (ONNX) runs
# safely on this CPU, and PyTorch is kept on its baseline kernels with
# ATEN_CPU_CAPABILITY=default, set before torch is imported.

import os

os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

import base64
import csv
import io
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request, send_file
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

PKT = timezone(timedelta(hours=5))
DATA_DIR = os.environ.get("DATA_DIR", "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "records.db")
db_lock = threading.Lock()
infer_lock = threading.Lock()

print("Loading YOLO plate model...")
model = YOLO("models/best.pt")

print("Loading YOLO vehicle model...")
vehicle_model = YOLO("models/yolov8n.pt")
VEHICLE_CLASSES = {2: "Car", 3: "Motorbike", 5: "Bus", 7: "Truck"}

print("Loading RapidOCR...")
ocr = RapidOCR()

print("AI Plate Scanner Ready!")


def db_connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS scans ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, plate TEXT, "
        "model TEXT, vehicle TEXT, ocr_conf REAL, det_conf REAL, image TEXT)"
    )
    conn.execute("CREATE TABLE IF NOT EXISTS watchlist (plate TEXT PRIMARY KEY)")
    return conn


with db_lock:
    _c = db_connect()
    _c.commit()
    _c.close()


def normalize_plate(text):
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def is_watched(text):
    norm = normalize_plate(text)
    if not norm:
        return False
    with db_lock:
        conn = db_connect()
        rows = conn.execute("SELECT plate FROM watchlist").fetchall()
        conn.close()
    return any(normalize_plate(r[0]) == norm for r in rows)


def maybe_save_record(plate):
    """Save a scan record, at most once per plate per 60 seconds."""
    text = plate.get("text", "")
    if text in ("", "TEXT NOT READABLE"):
        return
    if not any(ch.isdigit() for ch in text):
        return
    if plate.get("detection_confidence", 0) < 50:
        return
    now = datetime.now(PKT)
    with db_lock:
        conn = db_connect()
        row = conn.execute(
            "SELECT ts FROM scans WHERE plate = ? ORDER BY id DESC LIMIT 1",
            (text,),
        ).fetchone()
        if row:
            try:
                last = datetime.fromisoformat(row[0])
                if (now - last).total_seconds() < 60:
                    conn.close()
                    return
            except ValueError:
                pass
        cur = conn.execute(
            "INSERT INTO scans (ts, plate, model, vehicle, ocr_conf, det_conf,"
            " image) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                now.isoformat(),
                text,
                plate.get("model", ""),
                plate.get("vehicle", ""),
                plate.get("confidence", 0),
                plate.get("detection_confidence", 0),
                "",
            ),
        )
        rid = cur.lastrowid
        if plate.get("image"):
            fname = "%d.jpg" % rid
            try:
                with open(os.path.join(IMG_DIR, fname), "wb") as f:
                    f.write(base64.b64decode(plate["image"]))
                conn.execute(
                    "UPDATE scans SET image = ? WHERE id = ?", (fname, rid)
                )
            except Exception:
                pass
        conn.commit()
        conn.close()

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Plate Recognition System</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #0b1120; color: #e8eef8;
         font-family: Arial, sans-serif; }
  header { padding: 16px 20px; background: #0d1524;
           border-bottom: 1px solid #202c40; }
  .brand { font-size: 19px; font-weight: bold; letter-spacing: 1px; }
  .brand span { color: #20e6a0; }
  .sub { color: #8fa3c0; font-size: 13px; margin-top: 4px; }
  main { padding: 16px 20px; max-width: 640px; margin: 0 auto; }
  video, img.result { width: 100%; border-radius: 10px;
                      background: #000; display: block; }
  .stage { position: relative; }
  #overlay { position: absolute; left: 0; top: 0; width: 100%;
             height: 100%; pointer-events: none; }
  #conf, #photoConf { color: #8fa3c0; font-size: 14px; text-align: center;
          min-height: 18px; }
  a.download { display: block; text-align: center; margin-top: 10px;
               padding: 12px; border-radius: 8px; background: #26334d;
               color: #e8eef8; text-decoration: none; font-size: 15px; }
  .row { display: flex; gap: 10px; margin: 14px 0; }
  button { flex: 1; padding: 13px; font-size: 16px; border: none;
           border-radius: 8px; cursor: pointer; }
  .start { background: #20e6a0; color: #06281c; font-weight: bold; }
  .stop { background: #26334d; color: #e8eef8; }
  #status { color: #8fa3c0; font-size: 14px; min-height: 20px; }
  #plate { font-size: 30px; font-weight: bold; letter-spacing: 2px;
           color: #20e6a0; text-align: center; margin: 12px 0;
           word-break: break-all; }
  #plate.alert { color: #ff5a5a; }
  hr { border: none; border-top: 1px solid #202c40; margin: 22px 0; }
  h3 { margin: 0 0 10px 0; font-size: 16px; }
  input[type=file] { margin-bottom: 10px; color: #8fa3c0; }
  .photo-btn { width: 100%; background: #26334d; color: #e8eef8; }
</style>
</head>
<body>
<header>
  <div class="brand">AI PLATE <span>RECOGNITION</span> SYSTEM</div>
  <div class="sub">Live vehicle number plate scanning</div>
</header>
<main>
  <div class="stage">
    <video id="video" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
  </div>
  <div class="row">
    <button class="start" id="startBtn">Start Camera</button>
    <button class="stop" id="stopBtn" style="display:none">Stop</button>
  </div>
  <div id="status">Camera is off.</div>
  <div id="plate"></div>
  <div id="conf"></div>
  <img class="result" id="resultImg" style="display:none" alt="Detected plate">
  <a class="download" id="downloadBtn" style="display:none" download="plate.jpg">Download Plate Image</a>
  <a class="download" href="/records">View Scan Records</a>

  <hr>
  <h3>Photo Test</h3>
  <input type="file" id="photoInput" accept="image/*">
  <button class="photo-btn" id="photoBtn">Check Photo</button>
  <div id="photoStatus" style="color:#8fa3c0;font-size:14px;margin-top:10px"></div>
  <div id="photoPlate" style="font-size:24px;font-weight:bold;color:#20e6a0;text-align:center;margin:10px 0"></div>
  <div id="photoConf"></div>
  <img class="result" id="photoImg" style="display:none" alt="Detected plate in photo">
  <a class="download" id="photoDownload" style="display:none" download="plate.jpg">Download Plate Image</a>
</main>
<canvas id="canvas" style="display:none"></canvas>
<script>
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const statusEl = document.getElementById('status');
  const plateEl = document.getElementById('plate');
  const resultImg = document.getElementById('resultImg');
  const startBtn = document.getElementById('startBtn');
  const stopBtn = document.getElementById('stopBtn');
  const overlay = document.getElementById('overlay');
  const octx = overlay.getContext('2d');
  const confEl = document.getElementById('conf');
  const downloadBtn = document.getElementById('downloadBtn');
  const photoDownload = document.getElementById('photoDownload');
  let stream = null, timer = null, busy = false;
  let lastW = 0, lastH = 0;
  let audioCtx = null, lastBeepText = '', lastBeepTime = 0;

  function setStatus(t) { statusEl.textContent = t; }

  function beep(times) {
    try {
      audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      for (let i = 0; i < times; i++) {
        const o = audioCtx.createOscillator(), g = audioCtx.createGain();
        o.connect(g); g.connect(audioCtx.destination);
        o.frequency.value = 880;
        const t = audioCtx.currentTime + i * 0.28;
        g.gain.setValueAtTime(0.15, t);
        o.start(t); o.stop(t + 0.16);
      }
    } catch (e) {}
  }

  function drawBoxes(plates, vehicles) {
    overlay.width = video.clientWidth;
    overlay.height = video.clientHeight;
    octx.clearRect(0, 0, overlay.width, overlay.height);
    if (!lastW || !lastH) return;
    const sx = overlay.width / lastW, sy = overlay.height / lastH;
    (vehicles || []).forEach(v => {
      const x = v.bbox[0] * sx, y = v.bbox[1] * sy;
      const w = (v.bbox[2] - v.bbox[0]) * sx;
      const h = (v.bbox[3] - v.bbox[1]) * sy;
      octx.strokeStyle = '#4da3ff';
      octx.lineWidth = 2;
      octx.strokeRect(x, y, w, h);
      octx.font = 'bold 15px Arial';
      const tw = octx.measureText(v.label).width + 12;
      octx.fillStyle = '#4da3ff';
      octx.fillRect(x, Math.max(0, y - 22), tw, 22);
      octx.fillStyle = '#08182e';
      octx.fillText(v.label, x + 6, Math.max(15, y - 5));
    });
    (plates || []).forEach(p => {
      const x = p.bbox[0] * sx, y = p.bbox[1] * sy;
      const w = (p.bbox[2] - p.bbox[0]) * sx;
      const h = (p.bbox[3] - p.bbox[1]) * sy;
      octx.strokeStyle = p.watch ? '#ff5a5a' : '#20e6a0';
      octx.lineWidth = 3;
      octx.strokeRect(x, y, w, h);
      octx.font = 'bold 16px Arial';
      const label = p.text;
      const tw = octx.measureText(label).width + 12;
      octx.fillStyle = p.watch ? '#ff5a5a' : '#20e6a0';
      octx.fillRect(x, Math.max(0, y - 24), tw, 24);
      octx.fillStyle = '#06281c';
      octx.fillText(label, x + 6, Math.max(16, y - 6));
    });
  }

  async function sendFrame(source, w, h) {
    canvas.width = w; canvas.height = h;
    ctx.drawImage(source, 0, 0, w, h);
    const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.85));
    const form = new FormData();
    form.append('frame', blob, 'frame.jpg');
    const res = await fetch('/detect', { method: 'POST', body: form });
    return res.json();
  }

  function confText(p, all) {
    let t = '';
    if (p.vehicle) t += 'Vehicle: ' + p.vehicle + '  |  ';
    if (p.model) t += 'Model Year: 20' + p.model + '  |  ';
    t += 'Confidence: ' + p.confidence + '%  |  Detection: ' +
         p.detection_confidence + '%';
    if (all && all.length > 1) {
      t += '  |  Also: ' + all.slice(1).map(x => x.text).join(', ');
    }
    return t;
  }

  function showPlates(data, plateTarget, imgTarget, statusFn, confTarget, dlTarget) {
    if (data.plates && data.plates.length > 0) {
      const p = data.plates[0];
      plateTarget.textContent = p.text;
      statusFn(p.watch ? 'Watchlist plate detected.' : 'Plate detected.');
      if (confTarget) confTarget.textContent = confText(p, data.plates);
      if (p.image) {
        const url = 'data:image/jpeg;base64,' + p.image;
        imgTarget.src = url;
        imgTarget.style.display = 'block';
        if (dlTarget) {
          dlTarget.href = url;
          dlTarget.style.display = 'block';
        }
      }
      return p;
    }
    return null;
  }

  async function tick() {
    if (busy || !video.videoWidth) return;
    busy = true;
    try {
      const scale = 960 / video.videoWidth;
      lastW = 960;
      lastH = Math.round(video.videoHeight * scale);
      const data = await sendFrame(video, lastW, lastH);
      drawBoxes(data.plates, data.vehicles);
      const p = showPlates(data, plateEl, resultImg, setStatus, confEl, downloadBtn);
      if (p) {
        plateEl.className = p.watch ? 'alert' : '';
        const now = Date.now();
        if (p.text !== lastBeepText || now - lastBeepTime > 30000) {
          beep(p.watch ? 3 : 1);
          lastBeepText = p.text;
          lastBeepTime = now;
        }
      } else {
        setStatus('Live. Searching for a number plate...');
        confEl.textContent = '';
        plateEl.className = '';
      }
    } catch (e) {
      setStatus('Connection problem. Please stop and start again.');
    }
    busy = false;
  }

  async function start() {
    setStatus('Starting camera, please wait...');
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        },
        audio: false
      });
    } catch (e) {
      setStatus('Camera could not be opened. Please allow camera access.');
      return;
    }
    video.srcObject = stream;
    try { await video.play(); } catch (e) {}
    startBtn.style.display = 'none';
    stopBtn.style.display = 'block';
    setStatus('Live. Point the camera at a number plate.');
    timer = setInterval(tick, 1200);
  }

  function stopAll() {
    if (timer) { clearInterval(timer); timer = null; }
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    video.srcObject = null;
    startBtn.style.display = 'block';
    stopBtn.style.display = 'none';
    drawBoxes(null, null);
    setStatus('Camera is off.');
  }

  startBtn.addEventListener('click', start);
  stopBtn.addEventListener('click', stopAll);

  const photoInput = document.getElementById('photoInput');
  const photoBtn = document.getElementById('photoBtn');
  const photoStatus = document.getElementById('photoStatus');
  const photoPlate = document.getElementById('photoPlate');
  const photoConf = document.getElementById('photoConf');
  const photoImg = document.getElementById('photoImg');

  photoBtn.addEventListener('click', async () => {
    if (!photoInput.files || !photoInput.files[0]) {
      photoStatus.textContent = 'Please choose a photo first.';
      return;
    }
    photoStatus.textContent = 'Checking the photo, please wait...';
    photoPlate.textContent = '';
    photoConf.textContent = '';
    photoImg.style.display = 'none';
    const img = new Image();
    img.onload = async () => {
      try {
        const data = await sendFrame(img, img.naturalWidth, img.naturalHeight);
        if (!showPlates(data, photoPlate, photoImg,
            t => { photoStatus.textContent = t; }, photoConf, photoDownload)) {
          photoStatus.textContent = 'No number plate was found in this photo.';
        }
      } catch (e) {
        photoStatus.textContent = 'Connection problem. Please try again.';
      }
      URL.revokeObjectURL(img.src);
    };
    img.src = URL.createObjectURL(photoInput.files[0]);
  });
</script>
</body>
</html>
"""

RECORDS_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scan Records - AI Plate Recognition System</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; background: #0b1120; color: #e8eef8;
         font-family: Arial, sans-serif; }
  header { padding: 16px 20px; background: #0d1524;
           border-bottom: 1px solid #202c40; }
  .brand { font-size: 19px; font-weight: bold; letter-spacing: 1px; }
  .brand span { color: #20e6a0; }
  main { padding: 16px 20px; max-width: 860px; margin: 0 auto; }
  a { color: #20e6a0; }
  .bar { display: flex; gap: 10px; flex-wrap: wrap; margin: 14px 0; }
  input[type=text] { flex: 1; min-width: 160px; padding: 11px;
    border-radius: 8px; border: 1px solid #202c40; background: #0d1524;
    color: #e8eef8; font-size: 15px; }
  button, a.btn { padding: 11px 16px; border-radius: 8px; border: none;
    background: #26334d; color: #e8eef8; font-size: 15px; cursor: pointer;
    text-decoration: none; display: inline-block; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; }
  th, td { border-bottom: 1px solid #202c40; padding: 8px;
    text-align: left; font-size: 14px; vertical-align: middle; }
  th { color: #8fa3c0; }
  td img { width: 110px; border-radius: 6px; display: block; }
  .plate { font-weight: bold; color: #20e6a0; letter-spacing: 1px; }
  h3 { margin: 24px 0 8px 0; font-size: 16px; }
  .muted { color: #8fa3c0; font-size: 13px; }
</style>
</head>
<body>
<header><div class="brand">SCAN <span>RECORDS</span></div></header>
<main>
  <form class="bar" method="get" action="/records">
    <input type="text" name="q" value="{{ q }}" placeholder="Search plate number">
    <button type="submit">Search</button>
    <a class="btn" href="/records.csv{% if q %}?q={{ q }}{% endif %}">Download Excel Report (CSV)</a>
    <a class="btn" href="/">Back to Scanner</a>
  </form>
  <div class="muted">{{ rows|length }} record(s). The same plate is saved at most once per minute.</div>
  <table>
    <tr><th>Time</th><th>Plate</th><th>Vehicle</th><th>Model Year</th><th>Confidence</th><th>Image</th></tr>
    {% for r in rows %}
    <tr>
      <td>{{ r.ts }}</td>
      <td class="plate">{{ r.plate }}</td>
      <td>{{ r.vehicle }}</td>
      <td>{{ ('20' + r.model) if r.model else '' }}</td>
      <td>{{ r.ocr_conf }}%</td>
      <td>{% if r.image %}<img src="/record-image/{{ r.image }}" alt="Plate">{% endif %}</td>
    </tr>
    {% endfor %}
  </table>

  <h3>Watchlist</h3>
  <div class="muted">When a watchlist plate is scanned, the box turns red and the phone beeps three times.</div>
  <form class="bar" method="post" action="/watchlist/add">
    <input type="text" name="plate" placeholder="Plate number to watch, for example LE 338">
    <button type="submit">Add to Watchlist</button>
  </form>
  {% for w in watch %}
  <div class="bar" style="align-items:center">
    <span class="plate">{{ w }}</span>
    <a class="btn" href="/watchlist/remove?plate={{ w }}">Remove</a>
  </div>
  {% endfor %}
</main>
</body>
</html>
"""


def clean_text(text):
    """Keep only letters, digits, dashes and spaces, in upper case."""
    return re.sub(r"[^A-Z0-9\- ]", "", text.upper()).strip()


PLACE_WORDS = {
    "ISLAMABAD", "PUNJAB", "SINDH", "KHYBER", "PAKHTUNKHWA", "BALOCHISTAN",
    "AZAD", "KASHMIR", "GILGIT", "BALTISTAN", "ICT",
}

BRAND_WORDS = {
    "HONDA", "SUZUKI", "TOYOTA", "YAMAHA", "KAWASAKI", "KIA", "HYUNDAI",
    "NISSAN", "MITSUBISHI", "UNIQUE", "SUPER", "POWER", "STAR", "CROWN",
    "RAVI", "BOLAN", "MEHRAN", "CULTUS", "COROLLA", "CIVIC", "ALTO",
    "SPORTS", "TURBO", "EURO", "DELUXE",
}


def keep_line(text):
    """Decide whether an OCR line can belong to a number plate.

    Plate lines contain digits, or are a city or region name. Pure
    letter lines that are neither, for example a HONDA badge above the
    plate, are dropped so they are not merged into the reading.
    """
    t = clean_text(text)
    if not t:
        return False
    if any(ch.isdigit() for ch in t):
        return True
    words = t.replace("-", " ").split()
    if words and all(w in PLACE_WORDS for w in words):
        return True
    if any(w in BRAND_WORDS for w in words):
        return False
    return False


def split_model_year(parts):
    """Separate a 2-digit model year from the plate number parts.

    Punjab-style plates carry the model year next to the city code,
    for example "LE 18" over "338": the number is "LE 338" and 18 is
    the model year. Returns (number_parts, year_string).
    """
    year = ""
    out = []
    for p in parts:
        m = re.fullmatch(r"([A-Z]{2,3})[- ]?(\d{2})", p)
        if m and not year and 10 <= int(m.group(2)) <= 26:
            year = m.group(2)
            out.append(m.group(1))
        elif (re.fullmatch(r"\d{2}", p) and not year
              and 10 <= int(p) <= 26 and len(parts) > 1):
            year = p
        else:
            out.append(p)
    return out, year


def enhance_for_ocr(frame):
    """Brighten and equalize the frame so OCR reads better in low light."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l2, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def frame_text_lines(frame):
    """Run RapidOCR on the enhanced frame; return text lines with centres."""
    out, _ = ocr(enhance_for_ocr(frame))
    lines = []
    if out:
        for box, text, score in out:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            lines.append({
                "text": text,
                "score": float(score),
                "cx": sum(xs) / 4.0,
                "cy": sum(ys) / 4.0,
            })
    return lines


def detect_vehicles(frame):
    """Detect vehicles with the general model; return boxes with labels."""
    vehicles = []
    results = vehicle_model.predict(
        frame,
        conf=0.35,
        imgsz=640,
        device="cpu",
        classes=[2, 3, 5, 7],
        verbose=False,
    )
    for result in results:
        for box in result.boxes:
            label = VEHICLE_CLASSES.get(int(box.cls[0]))
            if label:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                vehicles.append((x1, y1, x2, y2, label))
    return vehicles


def vehicle_for_plate(plate_box, vehicles):
    """The vehicle whose box overlaps the plate box the most."""
    px1, py1, px2, py2 = plate_box
    best_label, best_area = "", 0
    for (x1, y1, x2, y2, label) in vehicles:
        ix = max(0, min(px2, x2) - max(px1, x1))
        iy = max(0, min(py2, y2) - max(py1, y1))
        area = ix * iy
        if area > best_area:
            best_area, best_label = area, label
    return best_label


@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/detect", methods=["POST"])
def detect():
    file = request.files.get("frame") or request.files.get("file")
    if not file:
        return jsonify({"plates": []})

    image_bytes = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"plates": []})

    with infer_lock:
        results = model.predict(
            frame,
            conf=0.35,
            imgsz=640,
            device="cpu",
            verbose=False,
        )
        vehicles = detect_vehicles(frame)

    lines = None
    plates = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            height, width = frame.shape[:2]
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height))

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            if lines is None:
                lines = frame_text_lines(frame)

            # The YOLO box can cover only part of the plate (often the
            # lower strip), while the number sits above it, so match OCR
            # lines against a generously expanded box. If nothing falls
            # inside, use all lines found in the frame.
            bw, bh = x2 - x1, y2 - y1
            ex1, ex2 = x1 - 0.8 * bw, x2 + 0.8 * bw
            ey1, ey2 = y1 - 2.5 * bh, y2 + 1.0 * bh
            inside = [l for l in lines
                      if ex1 <= l["cx"] <= ex2 and ey1 <= l["cy"] <= ey2]
            chosen = inside if inside else lines
            chosen = [l for l in chosen if keep_line(l["text"])]
            chosen = sorted(chosen, key=lambda l: l["cy"])

            parts = [clean_text(l["text"]) for l in chosen]
            parts = [p for p in parts if p]
            parts, model_year = split_model_year(parts)
            text = " ".join(parts).replace("- ", "-")

            ocr_confidence = 0
            if chosen:
                ocr_confidence = round(
                    sum(l["score"] for l in chosen) / len(chosen) * 100, 2
                )

            detection_confidence = round(float(box.conf[0]) * 100, 2)

            success, encoded = cv2.imencode(
                ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            crop_base64 = (
                base64.b64encode(encoded.tobytes()).decode("utf-8")
                if success else ""
            )

            plate = {
                "bbox": [x1, y1, x2, y2],
                "text": text if text else "TEXT NOT READABLE",
                "model": model_year,
                "vehicle": vehicle_for_plate((x1, y1, x2, y2), vehicles),
                "confidence": ocr_confidence,
                "detection_confidence": detection_confidence,
                "image": crop_base64,
                "watch": False,
            }
            plate["watch"] = is_watched(plate["text"])
            plates.append(plate)
            maybe_save_record(plate)

    vehicles_json = [
        {"bbox": [x1, y1, x2, y2], "label": label}
        for (x1, y1, x2, y2, label) in vehicles
    ]
    return jsonify({"plates": plates, "vehicles": vehicles_json})


@app.route("/records")
def records():
    q = (request.args.get("q") or "").strip()
    with db_lock:
        conn = db_connect()
        if q:
            rows = conn.execute(
                "SELECT ts, plate, model, vehicle, ocr_conf, image FROM scans"
                " WHERE plate LIKE ? ORDER BY id DESC LIMIT 500",
                ("%" + q.upper() + "%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT ts, plate, model, vehicle, ocr_conf, image FROM scans"
                " ORDER BY id DESC LIMIT 500"
            ).fetchall()
        watch = [r[0] for r in conn.execute(
            "SELECT plate FROM watchlist ORDER BY plate").fetchall()]
        conn.close()
    out = []
    for ts, plate, mdl, veh, conf, img in rows:
        try:
            ts = datetime.fromisoformat(ts).strftime("%d %b %Y, %I:%M %p")
        except ValueError:
            pass
        out.append({
            "ts": ts, "plate": plate, "model": mdl or "",
            "vehicle": veh or "", "ocr_conf": conf, "image": img or "",
        })
    return render_template_string(RECORDS_HTML, rows=out, q=q, watch=watch)


@app.route("/records.csv")
def records_csv():
    q = (request.args.get("q") or "").strip()
    with db_lock:
        conn = db_connect()
        if q:
            rows = conn.execute(
                "SELECT ts, plate, model, vehicle, ocr_conf, det_conf"
                " FROM scans WHERE plate LIKE ? ORDER BY id DESC",
                ("%" + q.upper() + "%",),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT ts, plate, model, vehicle, ocr_conf, det_conf"
                " FROM scans ORDER BY id DESC"
            ).fetchall()
        conn.close()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Time", "Plate", "Model Year", "Vehicle",
                     "OCR Confidence %", "Detection Confidence %"])
    for ts, plate, mdl, veh, ocr_c, det_c in rows:
        try:
            ts = datetime.fromisoformat(ts).strftime("%d %b %Y, %I:%M %p")
        except ValueError:
            pass
        writer.writerow([ts, plate, ("20" + mdl) if mdl else "",
                         veh or "", ocr_c, det_c])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=plate-records.csv"},
    )


@app.route("/record-image/<path:name>")
def record_image(name):
    safe = os.path.basename(name)
    path = os.path.join(IMG_DIR, safe)
    if not os.path.exists(path):
        return ("", 404)
    return send_file(path, mimetype="image/jpeg")


@app.route("/watchlist/add", methods=["POST"])
def watchlist_add():
    plate = clean_text(request.form.get("plate") or "")
    if plate:
        with db_lock:
            conn = db_connect()
            conn.execute(
                "INSERT OR IGNORE INTO watchlist (plate) VALUES (?)", (plate,)
            )
            conn.commit()
            conn.close()
    return records()


@app.route("/watchlist/remove")
def watchlist_remove():
    plate = clean_text(request.args.get("plate") or "")
    if plate:
        with db_lock:
            conn = db_connect()
            conn.execute("DELETE FROM watchlist WHERE plate = ?", (plate,))
            conn.commit()
            conn.close()
    return records()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
