#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python backend/download_model.py
.venv/bin/python backend/download_accurate.py || echo '[WARN] Accuracy models not ready; fast mode only.'
exec .venv/bin/python backend/server.py
