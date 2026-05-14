#!/bin/bash
cd "$(dirname "$0")"

if [ -n "$DOCKER" ]; then
    :
elif command -v docker >/dev/null 2>&1; then
    DOCKER="docker"
elif [ -x "/Applications/Docker.app/Contents/Resources/bin/docker" ]; then
    DOCKER="/Applications/Docker.app/Contents/Resources/bin/docker"
else
    echo "error: docker not found on PATH; set DOCKER=/path/to/docker" >&2
    exit 1
fi

if ! "$DOCKER" compose ps | grep -q "Up\|healthy"; then
    echo "Starting Postgres..."
    "$DOCKER" compose up -d
    echo "Waiting for healthy..."
    until "$DOCKER" compose ps | grep -q "healthy"; do sleep 1; done
    echo "Postgres is ready"
else
    echo "Postgres is already running"
fi
