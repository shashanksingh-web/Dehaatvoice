#!/usr/bin/env bash
# SE check-in calls (pilot): Hindi speech server + Exotel bridge + public tunnel.
#   ./run_checkin_calls.sh            then, in another terminal:  ./call_se.sh <phone> <name>
# Exotel settings come from .env (see .env.example). Transcripts land in calls/.
set -euo pipefail
cd "$(dirname "$0")"

set -a
# shellcheck disable=SC1091
source .env
set +a
source .venv/bin/activate

LOG_DIR="${LOG_DIR:-$HOME/Desktop}"
pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "Starting the Hindi speech server (log: $LOG_DIR/dehaatvoice.log)..."
./run_hindi.sh serve >"$LOG_DIR/dehaatvoice.log" 2>&1 &
pids+=($!)
until curl -s -o /dev/null http://127.0.0.1:8765/ 2>/dev/null; do
  kill -0 "${pids[0]}" 2>/dev/null || { echo "Speech server exited; see $LOG_DIR/dehaatvoice.log" >&2; exit 1; }
  sleep 2
done
echo "Speech server ready."

# Public URL so Exotel can reach the bridge. Use PUBLIC_BASE_URL from .env if set,
# otherwise start a temporary Cloudflare tunnel (brew install cloudflared).
if [[ -z "${PUBLIC_BASE_URL:-}" ]]; then
  if ! command -v cloudflared >/dev/null; then
    echo "Set PUBLIC_BASE_URL in .env or install cloudflared (brew install cloudflared)." >&2
    exit 1
  fi
  cloudflared tunnel --no-autoupdate --url http://localhost:${BRIDGE_PORT:-8090} >"$LOG_DIR/checkin_tunnel.log" 2>&1 &
  pids+=($!)
  for _ in $(seq 1 30); do
    PUBLIC_BASE_URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG_DIR/checkin_tunnel.log" | head -1 || true)
    [[ -n "$PUBLIC_BASE_URL" ]] && break
    sleep 1
  done
  [[ -n "$PUBLIC_BASE_URL" ]] || { echo "Tunnel did not start; see $LOG_DIR/checkin_tunnel.log" >&2; exit 1; }
  export PUBLIC_BASE_URL
fi

echo "Public URL: $PUBLIC_BASE_URL"
echo "Exotel streams calls to: ${PUBLIC_BASE_URL/https/wss}/exotel/stream"
echo "Place a call with: ./call_se.sh <phone> <name>"
uvicorn speech_to_speech.telephony.exotel_bridge:app --host 127.0.0.1 --port "${BRIDGE_PORT:-8090}"
