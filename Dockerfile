# AI Number Plate Recognition System - container definition.
#
# The pip step installs only from the local wheels/ folder in this
# project (--no-index), and both models are copied from models/.
# No Python library and no model is downloaded.
# The apt step installs three system libraries; on a machine with no
# internet at all, use the ready image file instead
# (see docker_load_and_run.sh).

FROM python:3.10-slim

WORKDIR /app

# This class of virtual CPU has no AVX support. Keep PyTorch on its
# baseline kernels so inference does not crash.
ENV ATEN_CPU_CAPABILITY=default
# Ultralytics stays fully offline: no update or telemetry checks.
ENV YOLO_OFFLINE=true

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
COPY wheels ./wheels
RUN pip install --no-cache-dir --no-index --find-links=wheels -r requirements.txt

COPY app.py .
COPY models ./models

EXPOSE 5000

CMD ["gunicorn", "--workers", "1", "--threads", "2", "--timeout", "120", "--bind", "0.0.0.0:5000", "app:app"]
