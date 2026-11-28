#!/usr/bin/env bash
# Build the image, start Spark, run Part A, Part B and the check against the PDF.
set -euo pipefail
cd "$(dirname "$0")"

# under sudo, still use the real user so outputs/ is not owned by root
export HOST_UID="${HOST_UID:-${SUDO_UID:-$(id -u)}}" HOST_GID="${HOST_GID:-${SUDO_GID:-$(id -g)}}"

docker compose build
docker compose up -d
sleep 5   # let the worker register with the master

docker compose exec -T spark-master \
  spark-submit --master spark://spark-master:7077 src/positional_index.py
docker compose exec -T spark-master python3 src/retrieval.py
docker compose exec -T spark-master python3 src/verify_reference.py

echo "Web UI: http://localhost:8501"
