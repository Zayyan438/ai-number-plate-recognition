# AI Number Plate Recognition System

A mobile camera based vehicle number plate recognition system. The phone opens a web page, sends camera frames to the application on the local machine, and the application detects the plate, reads its text, identifies the vehicle type, saves a scan record, and returns the result to be drawn live on the phone screen. No app installation is needed.

**This package is fully offline.** The code, both AI models and every Python library are inside this folder. Nothing is downloaded when the system is installed and nothing is downloaded while it runs. The camera stream travels only between the phone and the application on the local network; frames are processed in memory and are not sent to any outside service.

## Quick Start (offline)

Two ways to run, both without internet:

**Option 1: ready Docker image (recommended)**

Place the image file `pakistan-plate-app-v2-image.tar.gz` in this folder, then:

```bash
bash docker_load_and_run.sh
```

**Option 2: direct run (needs Python 3.10 on the machine)**

```bash
bash run_offline.sh
```

The script creates a local environment, installs the libraries from the `wheels/` folder only (pip runs with `--no-index`, so it cannot use the internet), and starts the server.

Then open `http://localhost:5000` on the machine itself, or `http://<machine-ip>:5000` from a phone connected to the same local network. Note: mobile browsers allow camera access on `localhost` and on HTTPS pages; for phone camera use over a local network address, serve the page over HTTPS or test from the machine's own browser first.

## Tech Stack

- *Language / Framework:* Python 3.10, Flask 3 (single-file application)
- *Server:* Gunicorn (1 worker, 2 threads, 120 second timeout)
- *Plate Detection:* YOLO (Ultralytics) with the trained model `models/best.pt`
- *Vehicle Detection:* YOLOv8 nano, general COCO model, included as `models/yolov8n.pt`
- *OCR:* RapidOCR on ONNX Runtime (CPU safe, works on CPUs without AVX)
- *Image Processing:* OpenCV (headless), NumPy, Pillow
- *Database:* SQLite (scan records and watchlist, in the local `data/` folder)
- *Frontend:* One HTML page with inline CSS and JavaScript (camera, canvas overlay, WebAudio beeps)
- *Libraries:* pinned in `requirements.txt`, supplied as wheel files in `wheels/` (CPU build of PyTorch; the system needs no GPU)

## System Architecture

```
Phone Browser (camera + live page)
        |  local network only (frames stay on site)
        v
Application (Flask + Gunicorn, app.py)
        |
        +-- YOLO plate model (best.pt)      -> plate position
        +-- RapidOCR (full frame)           -> plate text
        +-- YOLOv8 nano (general model)     -> vehicle type
        +-- SQLite (data/ folder)           -> scan records, watchlist
```

Every part runs in one application file, `app.py`. The phone never runs AI; it only captures frames and draws results. All processing happens on the local machine, in memory; frames are discarded after each scan. Only the scan records (plate text, time, confidence and the cropped plate image) are stored, in the local `data/` folder.

### CPU Safety

The server class this system targets may use a virtual CPU without AVX support. Two decisions follow from that:

- PyTorch is kept on baseline kernels with `ATEN_CPU_CAPABILITY=default`, set in the code, in the run script and in the Dockerfile, so YOLO inference cannot crash.
- OCR uses RapidOCR (ONNX) instead of EasyOCR, which crashed the worker on every scan on such a CPU.

---

## Modules & Working Flow

### 1. Live Plate Scanning

*File:* `app.py` (route `POST /detect`, page script)

#### Working Flow

1. The page opens the rear camera (ideal 1280x720) and shows a "Starting camera, please wait..." status until the video is playing.
2. Every 1.2 seconds the page draws the current frame to a canvas at 960 pixels wide and posts it as JPEG to `/detect` on the same local machine.
3. The server runs the YOLO plate model on the frame and the vehicle model on the same frame (under one inference lock, so the two models never run at the same moment on the CPU).
4. RapidOCR reads all text in the full frame, after a CLAHE brightness/contrast pass that helps in low light.
5. Text lines are matched to each plate: a line counts when its centre falls inside the plate box expanded by 0.8x width, 2.5x upward and 1.0x downward, because the printed number often sits partly above the tight detection box. If no line falls inside, all frame lines are used.
6. Lines are filtered (Module 6), sorted top to bottom, cleaned, and passed through the model year rule.
7. The server replies in JSON: plate text, model year, vehicle type, OCR confidence, detection confidence, plate box, cropped plate image (base64), and a watchlist flag.
8. The page draws the plate box in green (red for a watchlist hit) with the number as its label, a blue box with the vehicle type label around the vehicle, the big plate text, and the confidence line (Vehicle | Model Year | OCR % | Detection %). If several plates are in one frame, all boxes are drawn and the extra numbers are listed as "Also: ...".
9. A short beep sounds for a new plate (three beeps for a watchlist plate). The same plate does not beep again for 30 seconds.

### 2. Photo Test

*File:* `app.py` (same `/detect` route)

The user uploads any photo on the same page. The photo is sent to `/detect` at its natural size and the same detection, reading, and record flow runs. The result shows the plate text, the vehicle and confidence line, the cropped plate image, and a download button.

### 3. Vehicle Type Recognition

*File:* `app.py` (`detect_vehicles()`, `vehicle_for_plate()`)

- The general YOLOv8 nano model runs on every frame, restricted to the COCO classes car (2), motorcycle (3), bus (5), and truck (7), labelled Car, Motorbike, Bus, Truck.
- Each plate is assigned the vehicle whose box overlaps the plate box the most. A close-up plate photo with no vehicle in frame returns an empty type.
- Vehicle boxes are returned in the response (`vehicles`) and drawn on the live overlay in blue with the type as the label, so the type is visible during recording as well as in the details line below.

### 4. Scan Records

*File:* `app.py` (`maybe_save_record()`, routes `/records`, `/records.csv`, `/record-image/<name>`)

#### Rules

- A record is saved when the plate text contains a digit and the detection confidence is at least 50%.
- The same plate is saved at most once per 60 seconds, so a vehicle standing in front of the camera does not fill the records.
- Each record stores: time (Pakistan time), plate text, model year, vehicle type, OCR confidence, detection confidence, and the cropped plate image as a file under `data/images/`.
- Records are kept in the local `data/` folder, so they survive restarts and updates.

#### Records Page

- `/records` lists the latest 500 records with time, plate, vehicle, model year, confidence, and the plate image.
- A search box filters by plate number.
- "Download Excel Report (CSV)" exports the (filtered) records as a CSV file that opens in Excel.

### 5. Watchlist

*File:* `app.py` (`is_watched()`, routes `/watchlist/add`, `/watchlist/remove`)

- Watchlist numbers are managed on the records page (add by form, remove by link) and stored in the `watchlist` table.
- Matching ignores spaces and dashes.
- On a match, the plate box turns red, the status shows "Watchlist plate detected.", the plate text turns red, and the phone beeps three times.

### 6. Plate Text Rules

*File:* `app.py` (`clean_text()`, `keep_line()`, `split_model_year()`, `enhance_for_ocr()`)

- *Cleaning:* only upper case letters, digits, dashes, and spaces are kept.
- *Line filter:* a text line can belong to a plate only if it contains a digit, or it is a city/region word (ISLAMABAD, PUNJAB, SINDH, KHYBER PAKHTUNKHWA, BALOCHISTAN, AZAD KASHMIR, GILGIT BALTISTAN, ICT). Known vehicle brand words (HONDA, SUZUKI, TOYOTA, and similar) and other pure-letter lines are dropped, so a badge above the plate is not merged into the reading.
- *Model year rule:* Punjab style plates print a two digit model year (10-26) next to the city code, alone or attached (for example "LE18" over "338"). The year is separated from the number, so the result is the number "LE 338" with Model Year 2018.
- *Low light:* before OCR, the frame passes through CLAHE (contrast limited adaptive histogram equalization) on the lightness channel, which improves reading in poor light.

---

## API Endpoints

| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | The scanner page (live camera + Photo Test) |
| `/detect` | POST | Accepts a frame (form field `frame`, also accepts `file`); returns plates and vehicles in JSON |
| `/records` | GET | Records page with search (`?q=`) and the watchlist manager |
| `/records.csv` | GET | Excel-ready CSV export of the records (`?q=` filter applies) |
| `/record-image/<name>` | GET | A saved plate image |
| `/watchlist/add` | POST | Adds a plate number to the watchlist |
| `/watchlist/remove` | GET | Removes a plate number from the watchlist |

### `/detect` Response

```json
{
  "plates": [
    {
      "bbox": [82, 137, 220, 167],
      "text": "XX-111 ISLAMABAD",
      "model": "",
      "vehicle": "Car",
      "confidence": 90.68,
      "detection_confidence": 45.54,
      "image": "<base64 jpeg>",
      "watch": false
    }
  ],
  "vehicles": [
    { "bbox": [40, 60, 700, 500], "label": "Car" }
  ]
}
```

`model` is the two digit model year when the plate format carries one (Punjab style), otherwise empty. `vehicle` is empty when no vehicle is visible around the plate.

---

## Key Functions

| Function | File | Purpose |
|----------|------|---------|
| `detect()` | app.py | The `/detect` pipeline: models, OCR matching, rules, records |
| `frame_text_lines()` | app.py | RapidOCR over the enhanced frame; returns lines with centres and scores |
| `keep_line()` | app.py | Decides whether an OCR line can belong to a plate (brand filter) |
| `split_model_year()` | app.py | Separates the Punjab model year from the plate number |
| `enhance_for_ocr()` | app.py | CLAHE low-light enhancement before OCR |
| `detect_vehicles()` | app.py | Vehicle boxes from the general model (car, motorcycle, bus, truck) |
| `vehicle_for_plate()` | app.py | Assigns a plate to the vehicle box with the largest overlap |
| `maybe_save_record()` | app.py | Saves a scan record with the 60 second per-plate dedupe |
| `is_watched()` | app.py | Watchlist check with space/dash-insensitive matching |

---

## Database Overview

SQLite, one file (`data/records.db`), two tables:

| Table | Columns | Purpose |
|-------|---------|---------|
| `scans` | id, ts, plate, model, vehicle, ocr_conf, det_conf, image | One row per saved scan; `image` is the file name under `data/images/` |
| `watchlist` | plate (primary key) | Plate numbers that trigger the alert |

---

## Project Structure

```
plate-system-offline/
├── app.py                      # The complete application: server, models, rules, pages
├── requirements.txt            # Pinned library versions (installed from wheels/)
├── wheels/                     # Every Python library as a wheel file (offline install)
├── models/
│   ├── best.pt                 # Trained plate detection model
│   └── yolov8n.pt              # General vehicle model
├── run_offline.sh              # One-command offline run (Python 3.10)
├── docker_load_and_run.sh      # Run from the ready Docker image file
├── Dockerfile                  # Container definition; libraries install from wheels/
├── fine-tuning/
│   └── fine_tune_plate_model.ipynb   # Colab notebook for fine-tuning the plate model
├── demo-video.mp4              # Cleaned live phone test recording
└── data/                       # Created at run time: records.db and images/
```

## Notes

- *Repository:* the `wheels/` files are not committed to this Git repository because several wheel files exceed the 100 MB per-file limit of the hosting service. The complete wheels set is published on the repository's Releases page (release "Offline libraries (wheels)", tag `offline-v1`) as a split zip. Everything else, including both models, is in the repository.
- *Updating:* change `app.py` and restart the run script (or rebuild the container). Records and the watchlist are in `data/`, so they carry over.
- *Testing:* a sample plate photo posted to `/detect` should return the plate text with a high OCR confidence; the records page and the CSV export should open; a live phone test should show the green plate box, the blue vehicle box, and a saved record after a clear scan.
- *Known limits:* rickshaw is not a class in the general model, so rickshaws are labelled only after fine-tuning; vehicle type is empty on close-up plate photos; tilted plate straightening is planned with the fine-tuning round.

## Future Work

- Fine-tuning the plate model on new labelled images (notebook provided): all provinces, government and commercial plates, rickshaws and trucks, better night, distance, and angle reading.
- Gate mode: entry and exit time log per vehicle, built on the records table.
- The same detection on CCTV camera feeds.
