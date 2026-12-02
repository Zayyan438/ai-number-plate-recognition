#!/bin/bash
# AI Number Plate Recognition System - run from the ready Docker image.
#
# The image file already contains the code, every library and both
# models, so this route needs no internet at all, not even for setup.
#
# Place the image file next to this script:
#   pakistan-plate-app-v2-image.tar.gz
# Usage:  bash docker_load_and_run.sh
# Then open http://localhost:5000 in a browser on this machine, or
# http://<this-machine-ip>:5000 from a phone on the same local network.

set -e
cd "$(dirname "$0")"

docker load -i pakistan-plate-app-v2-image.tar.gz

docker run -d --name pakistan-plate-app --restart unless-stopped \
  -p 5000:5000 \
  -v "$(pwd)/data:/app/data" \
  pakistan-plate-app:v2

echo "Started. Open http://localhost:5000"
