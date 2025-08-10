#!/usr/bin/env bash
set -euo pipefail

IMAGE="${DOCKER_IMAGE:-iris-mlops:latest}"
PORT="${PORT:-8000}"

echo "Running $IMAGE on port $PORT ..."
docker run --rm -p ${PORT}:8000 "$IMAGE"
