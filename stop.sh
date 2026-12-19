#!/usr/bin/env bash
# Stop CreditGuard Streamlit Server cleanly
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$PROJECT_DIR/.pids/streamlit.pid"

if [ -f "$PID_FILE" ]; then
    PID="$(cat "$PID_FILE")"
    if kill -0 "$PID" >/dev/null 2>&1; then
        echo "Stopping CreditGuard (PID $PID)..."
        kill "$PID"
        sleep 1
        echo "Stopped."
    else
        echo "Process $PID is not running."
    fi
    rm -f "$PID_FILE"
else
    echo "No active CreditGuard PID file found."
fi
