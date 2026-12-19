#!/usr/bin/env bash
# Start CreditGuard Streamlit Dashboard on port 8501 (or STREAMLIT_PORT env var)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PORT="${STREAMLIT_PORT:-8501}"
PID_DIR="$PROJECT_DIR/.pids"
mkdir -p "$PID_DIR"

if [ ! -d ".venv" ]; then
    echo "Virtual environment not found. Running ./setup.sh first..."
    ./setup.sh
fi

if [ ! -f "models/final_model.joblib" ]; then
    echo "Trained model not found. Running training pipeline..."
    .venv/bin/python -m ml.train
fi

if [ -f "$PID_DIR/streamlit.pid" ]; then
    OLD_PID="$(cat "$PID_DIR/streamlit.pid")"
    if kill -0 "$OLD_PID" >/dev/null 2>&1; then
        echo "CreditGuard is already running (PID $OLD_PID) at http://localhost:$PORT"
        exit 0
    fi
fi

echo "Starting CreditGuard on http://localhost:$PORT ..."
nohup .venv/bin/streamlit run app.py \
    --server.port "$PORT" \
    --server.headless true \
    > "$PID_DIR/streamlit.log" 2>&1 &

APP_PID=$!
echo "$APP_PID" > "$PID_DIR/streamlit.pid"
sleep 2

if kill -0 "$APP_PID" >/dev/null 2>&1; then
    echo "CreditGuard is running (PID $APP_PID) -> http://localhost:$PORT"
    echo "Logs: $PID_DIR/streamlit.log"
    echo "Stop with: ./stop.sh"
else
    echo "ERROR: Failed to start Streamlit. Check $PID_DIR/streamlit.log" >&2
    cat "$PID_DIR/streamlit.log" >&2
    exit 1
fi
