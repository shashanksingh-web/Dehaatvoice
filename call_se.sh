#!/usr/bin/env bash
# Place a check-in call through the running bridge (start ./run_checkin_calls.sh first).
#   ./call_se.sh +919876543210 Ramesh ramesh.k@agrevolution.in   one SE (email = DeHaat sales_rep_email,
#                                                                 used to load their figures from Redshift)
#   ./call_se.sh --all [pilot_ses.csv]       every row of a name,phone,email CSV, one at a time
set -euo pipefail
BRIDGE="${BRIDGE_URL:-http://127.0.0.1:${BRIDGE_PORT:-8090}}"

call_one() {
  local phone="$1" name="${2:-}" email="${3:-}"
  local body
  body=$(python3 -c 'import json,sys; print(json.dumps({"phone": sys.argv[1], "name": sys.argv[2], "email": sys.argv[3]}))' \
    "$phone" "$name" "$email")
  echo "Calling ${name:-SE}..."
  curl -sS -X POST "$BRIDGE/calls" -H 'Content-Type: application/json' -d "$body"
  echo
}

if [[ "${1:-}" == "--all" ]]; then
  csv="${2:-pilot_ses.csv}"
  wait_s="${CALL_GAP_S:-240}"
  tail -n +2 "$csv" | while IFS=, read -r name phone email; do
    [[ -z "$phone" ]] && continue
    call_one "$phone" "$name" "${email:-}"
    echo "Waiting ${wait_s}s before the next call (one call at a time)..."
    sleep "$wait_s"
  done
elif [[ $# -ge 1 ]]; then
  call_one "$1" "${2:-}" "${3:-}"
else
  echo "Usage: $0 <phone> [name] [email] | --all [pilot_ses.csv]" >&2
  exit 1
fi
