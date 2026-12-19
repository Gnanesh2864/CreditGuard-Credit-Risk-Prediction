#!/usr/bin/env bash
# CreditGuard Setup Script (macOS Apple Silicon / Linux)
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "=== CreditGuard Local Setup ==="

# 1. Check Python 3.12 (fallback to python3)
if command -v python3.12 >/dev/null 2>&1; then
    PYTHON_BIN="python3.12"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    echo "ERROR: Python 3 is not installed. Please install Python 3.12." >&2
    exit 1
fi
echo "Using Python: $($PYTHON_BIN --version)"

# 2. Create virtual environment if missing
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment (.venv)..."
    "$PYTHON_BIN" -m venv .venv
fi

# 3. Install dependencies
echo "Installing Python dependencies..."
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q

# 4. Create required directories
mkdir -p data/raw data/processed models reports/figures database screenshots

# 5. Initialize SQLite database
echo "Initializing SQLite database..."
.venv/bin/python -c "from database.db import init_db; print('DB ready at:', init_db())"

# 6. Check dataset availability
if [ ! -f "data/raw/default of credit card clients.xls" ]; then
    echo "Downloading UCI Default of Credit Card Clients dataset..."
    .venv/bin/python scripts/download_dataset.py || {
        echo "Automatic download failed. Download manually from:"
        echo "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
        echo "and extract 'default of credit card clients.xls' into data/raw/"
    }
else
    echo "Dataset already present in data/raw/."
fi

# 7. Train models if artifacts are missing
if [ ! -f "models/final_model.joblib" ]; then
    echo "Training Logistic Regression and Random Forest models..."
    .venv/bin/python -m ml.train
else
    echo "Trained model artifacts already exist in models/."
fi

echo ""
echo "=== Setup Complete! ==="
echo "Start CreditGuard with: ./start.sh"
echo "Run tests with:         .venv/bin/pytest -v"
