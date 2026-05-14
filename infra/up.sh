#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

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

echo "Starting Postgres..."
cd "$SCRIPT_DIR"
"$DOCKER" compose up -d

echo "Waiting for Postgres..."
until "$DOCKER" compose ps | grep -q "healthy"; do
    sleep 1
done
echo "Postgres is ready"

echo "Checking Ollama..."
if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "Ollama is ready"
else
    echo "WARNING: Ollama not running at localhost:11434. Embeddings will not work."
fi

echo ""
echo "All systems ready. Start Hermes with:"
echo "  hermes -s hermes-pg-memory"
