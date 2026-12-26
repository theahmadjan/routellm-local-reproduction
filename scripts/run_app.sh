#!/usr/bin/env bash
# Start the model servers and the demo at http://127.0.0.1:8000 (Ctrl+C stops the web app; servers.sh stop frees the GPU)
cd "$(dirname "$0")/.." && scripts/servers.sh start && exec .venv/bin/uvicorn app.server:app --host 127.0.0.1 --port 8000
