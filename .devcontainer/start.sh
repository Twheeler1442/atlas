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
cat <<'MSG'

  ATLAS command center starting (preview tab; Ports tab globe icon for a full browser tab).

  YOUR OWN DATA: in the command center choose New analysis -> Choose a file.
  The file is stored in this Codespace (GitHub's cloud, your account), not on your computer.
  Terminal instead? Drag a CSV onto data/ and run: atlas start data/your_file.csv  (guide: data/README.md)

MSG
exec python -m atlas.cli serve
