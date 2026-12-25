#!/bin/sh
# Start the bundled llama.cpp server (unless LOCAL_LLM_URL points elsewhere or
# START_LLAMA=0), then the API. If either process exits the container exits,
# so the platform restarts it instead of serving half an app.
set -eu

PORT="${PORT:-7860}"
START_LLAMA="${START_LLAMA:-1}"
pids=""

if [ "$START_LLAMA" = "1" ] && [ -f "${LLAMA_MODEL_PATH:-}" ]; then
  # --reasoning-budget 0 turns off Qwen3's "thinking" pass, which would
  # otherwise double the wait on a 2-core CPU for no visible benefit.
  llama-server \
    --model "$LLAMA_MODEL_PATH" \
    --alias "${LOCAL_LLM_MODEL:-local}" \
    --host 127.0.0.1 --port 8080 \
    --ctx-size "${LLAMA_CTX:-4096}" \
    --threads "${LLAMA_THREADS:-2}" \
    --parallel 1 \
    --reasoning-budget 0 \
    --no-webui \
    --log-disable &
  pids="$!"
  echo "llama-server starting (pid $pids)"
fi

# No --forwarded-allow-ips='*': with it uvicorn takes the first X-Forwarded-For
# entry, which a visitor can set. The app reads the header itself
# (src/opsonafit/api/ratelimit.py, FORWARDED_HOPS).
python -m uvicorn opsonafit.main:app --host 0.0.0.0 --port "$PORT" &
pids="$pids $!"

# Exit as soon as any child exits.
trap 'kill $pids 2>/dev/null' INT TERM
while :; do
  for p in $pids; do
    if ! kill -0 "$p" 2>/dev/null; then
      echo "process $p exited; stopping container"
      kill $pids 2>/dev/null || true
      exit 1
    fi
  done
  sleep 2
done
