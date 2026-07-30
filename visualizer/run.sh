#!/usr/bin/env bash
# Start the backend and the Vite dev server together. Ctrl-C stops both.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  echo "No .venv - creating one and installing backend deps..."
  python3 -m venv .venv
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r backend/requirements.txt
fi

if [ ! -f data/embeddings.npy ]; then
  echo "No data/embeddings.npy - generating placeholders..."
  .venv/bin/python scripts/make_fake_data.py
fi

if [ ! -d frontend/node_modules ]; then
  echo "Installing frontend deps..."
  (cd frontend && npm install)
fi

cleanup() { kill 0 2>/dev/null || true; }
trap cleanup EXIT INT TERM

(cd backend && ../.venv/bin/python -m uvicorn main:app \
  --host 127.0.0.1 --port 8077 --reload) &
(cd frontend && npm run dev) &

echo
echo "  backend  http://127.0.0.1:8077/api/dataset"
echo "  app      http://localhost:5173"
echo
wait
