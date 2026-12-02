#!/bin/bash
# AI Number Plate Recognition System - fully offline run script.
#
# Everything this system needs is inside this folder: the code, both
# models (models/) and every Python library (wheels/). Nothing is
# downloaded at install time or at run time.
#
# Requirement: Python 3.10 on this machine (Linux x86_64).
# Usage:  bash run_offline.sh
# Then open http://localhost:5000 in a browser on this machine, or
# http://<this-machine-ip>:5000 from a phone on the same local network.

set -e
cd "$(dirname "$0")"

# Keep PyTorch on baseline kernels: safe on CPUs without AVX support.
export ATEN_CPU_CAPABILITY=default
# Ultralytics stays fully offline: no update or telemetry checks.
export YOLO_OFFLINE=true

PY=python3.10
command -v $PY >/dev/null 2>&1 || PY=python3

if [ ! -d .venv ]; then
  $PY -m venv .venv
fi

# Install the libraries from the local wheels folder only.
# --no-index means pip cannot reach the internet even if it tries.
.venv/bin/pip install --no-index --find-links=wheels -r requirements.txt

mkdir -p data

exec .venv/bin/gunicorn --workers 1 --threads 2 --timeout 120 \
  --bind 0.0.0.0:5000 app:app
