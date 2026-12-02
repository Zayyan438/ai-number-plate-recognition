# Wheels: Offline Python Libraries

This folder holds every Python library the AI Number Plate Recognition System needs, in the form of **wheel files** (`.whl`).

A wheel is a ready-made, installable package of a library. Normally `pip` downloads wheels from the internet at install time. Here the wheels are supplied inside the project, so the system installs with **no internet and no dependency on any outside site**:

```bash
pip install --no-index --find-links=wheels -r requirements.txt
```

`--no-index` tells pip to use only this folder. The `run_offline.sh` script in the project root runs this command automatically, and the `Dockerfile` uses the same folder when building the container.

## Platform

- Python **3.10** (cp310), Linux **x86_64** (manylinux)
- PyTorch is the **CPU build** (`+cpu`): the system needs no GPU, and no CUDA libraries are included
- Versions are pinned in `requirements.txt` (project root) and match the versions the live system runs

## Main Libraries

| Library | Version | Used for |
|---------|---------|----------|
| Flask | 3.1.3 | The web application and its routes (`/`, `/detect`, `/records`) |
| Gunicorn | 27.0.1 | The production server that runs the application |
| Werkzeug | 3.1.9 | HTTP layer under Flask |
| Ultralytics | 8.4.225 | YOLO framework: loads and runs both detection models |
| PyTorch (CPU) | 2.14.1+cpu | The engine under YOLO inference |
| TorchVision | 0.29.2+cpu | Image transforms used by Ultralytics |
| RapidOCR (ONNX Runtime) | 1.4.4 | Reads the plate text from the frame |
| ONNX Runtime | 1.23.2 | Runs the OCR models on CPU, safe on CPUs without AVX |
| OpenCV (headless) | 4.11.0.86 | Image handling, frame enhancement, plate crops |
| NumPy | 1.26.4 | Array and image data handling |
| Pillow | 12.3.0 | Image decoding support |
| Matplotlib | 3.10.9 | Plotting utilities used internally by Ultralytics |
| Polars | 2.0.0 | Data handling used internally by Ultralytics |

## Supporting Libraries

These are required by the main libraries above and are included so the offline install is complete:

blinker, certifi, charset-normalizer, click, coloredlogs, contourpy, cycler, filelock, flatbuffers, fonttools, fsspec, humanfriendly, idna, itsdangerous, Jinja2, kiwisolver, MarkupSafe, mpmath, networkx, nvidia-ml-py (GPU info binding used by Ultralytics; harmless on CPU-only machines), opencv-python, packaging, polars-runtime-32, protobuf, psutil, pyclipper, pyparsing, python-dateutil, PyYAML, requests, setuptools, shapely, six, sympy, tqdm, typing_extensions, tzdata, ultralytics-thop, urllib3.

## Notes

- Total size of this folder: about **438 MB**. The largest file is the PyTorch CPU wheel (about 196 MB).
- These wheel files are not committed to the Git repository itself, because several exceed the 100 MB per-file limit. The complete set is published on the repository's Releases page (release "Offline libraries (wheels)", tag `offline-v1`) as a split zip: download all five parts (`wheels-part-aa` to `wheels-part-ae`), join them into `wheels.zip`, and unzip. The same folder also travels with the offline delivery package.
- Do not rename or delete individual wheel files: the install resolves the exact pinned versions from `requirements.txt`, and a missing file stops the offline install.
- To rebuild this folder on a machine with internet (maintainers only):

```bash
pip download -d wheels --only-binary=:all: \
  --python-version 310 --abi cp310 --implementation cp \
  --platform manylinux_2_28_x86_64 \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  -r requirements.txt
```
