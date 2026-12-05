#!/usr/bin/env bash
# Score a model on Spider dev (961 questions, 3 seeds) in the public Halo vLLM image (halo:vllm-0.32.0-1.3.0), from the repo root:
#   MODEL=<HF repo or local path> EVAL_DIR=<folder> bash competition/run_eval.sh
#   MODEL      the model to serve (default Qwen/Qwen3-4B, the base)
#   EVAL_DIR   folder made by sqlrl/make_eval_bundle.py (items.jsonl + databases/)
#   EVAL_REPO  or a Hugging Face dataset repo with that same layout (used when EVAL_DIR is not set)
#   OUT        where the result json goes (default /tmp/sqlrl_eval, outside the repo)
#   SEEDS      sampling seeds, space separated (default "0 1 2"; the judges can pass one, e.g. SEEDS=7)
# Same sampling for every model: temperature 0.6, max 1024 tokens, thinking off.
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-4B}
OUT=${OUT:-/tmp/sqlrl_eval}
mkdir -p "$OUT"

if [ -z "${EVAL_DIR:-}" ]; then
  [ -n "${EVAL_REPO:-}" ] || { echo "set EVAL_DIR or EVAL_REPO" >&2; exit 1; }
  EVAL_DIR=$(python3 -c "from huggingface_hub import snapshot_download as s; import sys; print(s(sys.argv[1], repo_type='dataset'))" "$EVAL_REPO")
fi

vllm serve "$MODEL" --served-model-name m --max-model-len 8192 --seed 0 --port 8000 > "$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

# wait up to 10 minutes for the model to load
for _ in $(seq 300); do
  kill -0 $SERVER 2>/dev/null || { echo "vllm exited, see $OUT/vllm.log" >&2; exit 1; }
  curl -sf http://localhost:8000/health >/dev/null && break
  sleep 2
done

cd sqlrl
python3 run_eval.py --items "$EVAL_DIR/items.jsonl" --model m --base-url http://localhost:8000/v1 \
  --no-think --workers 64 --seeds ${SEEDS:-0 1 2} --out "$OUT/spider_dev.json"
