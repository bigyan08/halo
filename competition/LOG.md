# Log

What ran, command, seed, result, next step.

## 2026-12-04
- Setup checks pass; acknowledgment, track ft-hf and model Qwen/Qwen3-4B recorded.
- `modal run competition/modal_check.py` (H100): nvidia-smi and `halo --help` work in `halo:hopper` (run by the user).
- Copied sqlrl/ in and reviewed it. Fixes: eval raises on API failure instead of scoring an empty reply; unclosed
  `<think>` is dropped; table-read check uses the SQLite authorizer instead of a `from` regex; 1 and 1.0 compare
  equal; lenient text decoding; ATTACH denied. 8 tests in `sqlrl/test_reward.py` pass.
- `python sqlrl/run_eval.py --items <fresh_s1000>/items.jsonl --model __gold__` gives 1.000, `__bad__` gives 0.000.
  `make_fresh_items.py --seed 1000` is deterministic (identical items.jsonl on two runs).
- Known limit: `SELECT 3 FROM t LIMIT 1` still counts as reading a table. Plan: run queries on fuzzed DB copies in GRPO.
- Phase 1 (GPU path) PASSED. Command: `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_smoke_sft.py`
  (1x H100, image `halo:hopper-1.3.0`, Qwen3-4B-Instruct-2507 LoRA r=64, 2000 UltraChat rows, 10 steps, batch 4 x accum 4,
  packed 4096). Steady step time about 3.5 s (8.8 s first step), whole training 40 s, loss 1.77 -> 1.59. Not a result,
  plumbing only. First try failed in seconds: whitehalo looked for docker; fixed with `HALO_IN_CONTAINER=1` in the image env.
- Modal client runs from a scratch venv (`pip install modal`); login comes from `~/.modal.toml`.
- Next: Phase 2, baseline. Prep Spider dev, fresh items, score base Qwen3-4B. Needs the Spider files (user must download them).
