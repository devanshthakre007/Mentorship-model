#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/frontend"
if [[ ! -d node_modules ]]; then
  npm install
fi
PORT="${PORT:-3000}"
echo "Starting UI on http://localhost:${PORT}"
exec npm run dev -- --port "$PORT"
