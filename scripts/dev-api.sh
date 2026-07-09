#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

cd "$ROOT/backend"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi

if [[ ! -f "$ROOT/data/indexes/bm25.pkl" ]]; then
  echo "No index found — building..."
  python scripts/build_index.py --force --local-embeddings
fi

echo "Starting API on http://127.0.0.1:8000"
exec uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
