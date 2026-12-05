#!/usr/bin/env bash
# Rebuild the final model from the released data, on one H100 in the public Halo image (hopper-1.3.0), from the repo root:
#   bash competition/reproduce.sh
# Stages: SFT -> merge -> offline GRPO -> merge -> rejection-sampling SFT -> merge -> weight blend (a = 0.8). The submitted model lands in $WORK/models/final-blend-0.8.
# The sampled data of stages 2 and 3 (GRPO groups, rejection-sampling rows) is released, so no vLLM server is needed here.
#   WORK       scratch folder for data, checkpoints and merged models (default /tmp/sqlrl_run)
#   DATA_REPO  Hugging Face dataset repo holding sft/train.jsonl, grpo/r1_fuzzed/groups.jsonl and rft/train.jsonl
#   DATA_DIR   or a local folder with that same layout (used instead of DATA_REPO)
#   MAX_STEPS  smoke test only: stop every stage after this many steps (the numbers then mean nothing)
set -euo pipefail

WORK=${WORK:-/tmp/sqlrl_run}
CFG_DIR=competition/configs
mkdir -p "$WORK/data" "$WORK/cfg" "$WORK/models" "$WORK/checkpoints"

# 1. data
if [ -n "${DATA_DIR:-}" ]; then
  cp -r "$DATA_DIR"/. "$WORK/data/"
elif [ -n "${DATA_REPO:-}" ]; then
  for f in sft/train.jsonl grpo/r1_fuzzed/groups.jsonl rft/train.jsonl; do
    mkdir -p "$WORK/data/$(dirname "$f")"
    python -c "from huggingface_hub import hf_hub_download as d; import shutil, sys; shutil.copy(d(sys.argv[1], sys.argv[2], repo_type='dataset'), sys.argv[3])" \
      "$DATA_REPO" "$f" "$WORK/data/$f"
  done
else
  echo "set DATA_REPO or DATA_DIR" >&2; exit 1
fi

# 2. the configs name /mnt/halo (our Modal volume): point them at $WORK
for name in sft_qwen3_4b_sql grpo_qwen3_4b_sql sft_qwen3_4b_sql_rft; do
  sed "s#/mnt/halo#$WORK#g" "$CFG_DIR/$name.yaml" > "$WORK/cfg/$name.yaml"
done

# the original runs ended at step 200 (SFT), 640 (GRPO: a 941-step schedule stopped by a time cap, so this run trains all 941 and keeps checkpoint 640) and 54 (rejection-sampling SFT)
if [ -n "${MAX_STEPS:-}" ]; then
  FLAGS="--max_steps=$MAX_STEPS --save_steps=$MAX_STEPS --eval_steps=$MAX_STEPS"
  SFT_STEP=$MAX_STEPS; GRPO_STEP=$MAX_STEPS; RFT_STEP=$MAX_STEPS
else
  FLAGS=""; SFT_STEP=200; GRPO_STEP=640; RFT_STEP=54
fi
merge() {  # adapter folder, output folder
  python scripts/after_training/merge_peft_adapters.py --adapter_dir "$1" --output_dir "$2"
}

# 3. stage 1: SFT on Spider train + verified synthetic rows (seed 42)
halo launch sft "$WORK/cfg/sft_qwen3_4b_sql.yaml" -n 1 $FLAGS
merge "$WORK/checkpoints/sft-v1/checkpoint-$SFT_STEP" "$WORK/models/sft-v1-merged"
echo "stage 1 done at ${SECONDS}s"

# 4. stage 2: offline GRPO on the released groups (keep every checkpoint so step 640 survives)
halo launch grpo/offline "$WORK/cfg/grpo_qwen3_4b_sql.yaml" -n 1 --save_total_limit=40 $FLAGS
merge "$WORK/checkpoints/grpo-r1/checkpoint-$GRPO_STEP" "$WORK/models/grpo-r1-merged"
echo "stage 2 done at ${SECONDS}s"

# 5. stage 3: rejection-sampling SFT on the GRPO model's own clean, correct answers
halo launch sft "$WORK/cfg/sft_qwen3_4b_sql_rft.yaml" -n 1 $FLAGS
merge "$WORK/checkpoints/rft-r1/checkpoint-$RFT_STEP" "$WORK/models/final-v2-merged"

echo "stage 3 done at ${SECONDS}s"

# 6. stage 4: mix the weights 80% tuned + 20% base (recovers instruction following at about -0.5 points on Spider dev)
BASE_DIR=$(python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-4B', allow_patterns=['*.safetensors', '*.json']))")
python sqlrl/blend_weights.py --base "$BASE_DIR" --tuned "$WORK/models/final-v2-merged" --alpha 0.8 --out "$WORK/models/final-blend-0.8"
echo "stage 4 done at ${SECONDS}s"
echo "submitted model: $WORK/models/final-blend-0.8 (unblended: $WORK/models/final-v2-merged)"
