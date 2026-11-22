#!/usr/bin/env bash
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -x ".venv-demo/bin/python" ]; then
    PYTHON=".venv-demo/bin/python"
else
    PYTHON="python3"
fi

if [ "$(uname -s)" = "Darwin" ]; then
    (sleep 1 && open "http://127.0.0.1:8501") &
fi

exec "$PYTHON" -m uvicorn demo_app.server:app --host 127.0.0.1 --port 8501
