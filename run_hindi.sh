#!/usr/bin/env bash
# Hindi voice agent.
#   ./run_hindi.sh web     browser UI at http://localhost:7860
#   ./run_hindi.sh serve   speech server only (used by run_checkin_calls.sh for phone calls)
#   ./run_hindi.sh         default: web for the online engine, push-to-talk in the terminal for local
#
# Engine (S2S_ENGINE in .env):
#   gemini-live (default)  everything online in one Gemini Live session: nothing loads on this Mac
#   local                  Qwen3-ASR (MLX) -> Gemini/OpenRouter LLM -> Kokoro hf_alpha (MLX), ~7 GB RAM
# Settings come from .env next to this script (see .env.example).
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -f .env ]]; then
  echo "Missing .env. Copy .env.example to .env and set GEMINI_API_KEY." >&2
  exit 1
fi
set -a
# shellcheck disable=SC1091
source .env
set +a
source .venv/bin/activate

ENGINE="${S2S_ENGINE:-gemini-live}"
MODE="${1:-}"
[[ $# -gt 0 ]] && shift

if [[ "$ENGINE" == "gemini-live" ]]; then
  if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "S2S_ENGINE=gemini-live needs GEMINI_API_KEY in .env." >&2
    exit 1
  fi
  echo "Engine: Gemini Live (${GEMINI_LIVE_MODEL:-gemini-4-live}), online - no local models"
  SERVER_CMD=(uvicorn speech_to_speech.cloud.gemini_live_proxy:app --host 127.0.0.1 --port 8765 --log-level warning)
  [[ -z "$MODE" ]] && MODE=web
else
  # Local pipeline. Keys go through the environment, not flags, so they do not show up in `ps`.
  if [[ -n "${GEMINI_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="$GEMINI_API_KEY"
    BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
    MODEL="${GEMINI_MODEL:-gemini-3.5-flash-lite}"
    # Gemini rejects the default chat_template_kwargs; reasoning_effort replaces it.
    EXTRA_ARGS=(--responses_api_reasoning_effort minimal)
  elif [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="$OPENROUTER_API_KEY"
    BASE_URL="https://openrouter.ai/api/v1"
    EXTRA_ARGS=()
    MODEL="${OPENROUTER_MODEL:-meta-llama/llama-3.1-8b-instruct}"
  else
    echo "Set GEMINI_API_KEY or OPENROUTER_API_KEY in .env." >&2
    exit 1
  fi
  echo "Engine: local models; LLM $MODEL via $BASE_URL"

  PROMPT="आप देहात के एक मददगार कृषि सहायक हैं। हमेशा केवल हिंदी में, देवनागरी लिपि में जवाब दें। \
अंग्रेज़ी शब्द, अंक, सूची, मार्कडाउन या इमोजी का प्रयोग न करें; संख्याएँ शब्दों में लिखें। \
जवाब छोटे रखें: अधिकतम दो छोटे वाक्य।"

  PIPELINE_ARGS=(
    --stt qwen3-asr
    --qwen3_asr_model_name "${STT_MODEL:-mlx-community/Qwen3-ASR-1.7B-4bit}"
    --qwen3_asr_language hi
    --llm_backend chat-completions
    --responses_api_base_url "$BASE_URL"
    --model_name "$MODEL"
    --init_chat_prompt "$PROMPT"
    --tts kokoro
    --kokoro_lang_code h
    --kokoro_voice hf_alpha
    "${EXTRA_ARGS[@]}"
  )
  SERVER_CMD=(speech-to-speech serve "${PIPELINE_ARGS[@]}" --host 127.0.0.1 --port 8765 "$@")
  if [[ "$MODE" != "web" && "$MODE" != "serve" ]]; then
    exec speech-to-speech local "${PIPELINE_ARGS[@]}" --local_audio_push_to_talk "$@"
  fi
fi

if [[ "$MODE" == "serve" ]]; then
  exec "${SERVER_CMD[@]}"
fi

# Browser UI: the speech server on :8765 plus the demo web app on :7860.
if [[ ! -d demo/node_modules || ! -x demo/.venv/bin/uvicorn ]]; then
  echo "Installing the web UI dependencies (first run only)..."
  npm ci --prefix demo
  python3.12 -m venv demo/.venv
  demo/.venv/bin/pip install -q -r demo/requirements.txt
fi

"${SERVER_CMD[@]}" &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null' EXIT INT TERM

echo "Starting the speech server; the page opens when it is ready..."
until curl -s -o /dev/null http://127.0.0.1:8765/ 2>/dev/null; do
  kill -0 "$SERVER_PID" 2>/dev/null || { echo "Speech server exited." >&2; exit 1; }
  sleep 1
done
( sleep 2; open http://localhost:7860/ ) &
SPEECH_TO_SPEECH_URL=ws://localhost:8765/v1/realtime \
  demo/.venv/bin/uvicorn --app-dir demo server:app --host 127.0.0.1 --port 7860
