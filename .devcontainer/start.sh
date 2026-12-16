#!/usr/bin/env bash
# Starts the ATLAS command center in a Codespace. Runs the demo first if no run exists yet.
set -e
if (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "ATLAS command center is already running on port 8000 (see the Ports tab)."
  exit 0
fi
if ! ls reports/run_*.md >/dev/null 2>&1; then
  echo "No demo run found yet; running the demo (about 30 seconds)..."
  python -m atlas.cli demo
fi
echo "Starting the ATLAS command center. It opens in a preview tab; use the Ports tab globe icon for a full browser tab."
exec python -m atlas.cli serve
