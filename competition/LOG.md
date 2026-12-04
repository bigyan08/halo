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
- Next: Phase 1, Modal run of the shipped Qwen3-4B LoRA example for a few steps (needs the user's OK on cost).
