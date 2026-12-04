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
- Spider: official Yale `spider_data.zip` via the HF re-host `HAL-9001/spider-databases` (Google Drive refused gdown);
  SHA256 matches the one the repo publishes (00636695...b121b). Stored outside the repo in `~/Desktop/halo-comp/data/spider`.
  `python sqlrl/prep_spider.py --spider-dir ../data/spider/spider_data --split dev --out ../data/sqlrl/spider_dev`
  keeps 961 of 1034 dev items (gold runs and is non-trivial). Dev (20 dbs) and train_spider (140 dbs) share no database.
- Phase 2 baseline NOT run yet. `qwen/qwen3-4b` is not on OpenRouter any more (only qwen3-14b, 30b-a3b and similar), so the
  base model cannot be scored there. Wrote `competition/modal_eval.py` (vLLM on 1x H100, serves the model, runs run_eval.py on
  Spider dev + fresh_s1000, 3 seeds, thinking off). Fresh items made: `make_fresh_items.py --seed 1000 --n-dbs 20 --per-db 10`
  (200 items). Waiting for the user's OK to spend about $1-2 of Modal credit on it.
- Modal doc gap: the vLLM image has `python3` but no `python`, and Modal fails with "unable to determine the version of
  Python"; fixed by `ln -sf /usr/bin/python3 /usr/local/bin/python` in the image build.
- Phase 2 baseline DONE. Command: `MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label base`
  (vLLM 0.32.0 image, 1x H100, thinking off, temperature 0.6, max_tokens 1024, seeds 0 1 2; results in competition/results/).
  First launch failed at startup (path computed at import time inside the container); fixed with `modal.is_local()`.
  - Spider dev (961 items): accuracy 0.649 +/- 0.005 (seeds 0.657, 0.646, 0.645), avg 31.7 completion tokens;
    last seed: 620 correct, 295 wrong, 46 error. About 35 points of headroom.
  - fresh_s1000 (200 items): accuracy 1.000 on all three seeds, avg 21.6 tokens. NO headroom: the generator is too easy
    (8 templates, 2 tables). It cannot show a gain, so it must get harder before it counts as the fresh-item check.
- Next: harden make_fresh_items.py (more question types and tables), then Phase 3 data.
- Fresh generator hardened (`sqlrl/make_fresh_items.py`, tests in `sqlrl/test_fresh_items.py`, 15 sqlrl tests pass): 3 tables per
  database, 22 question kinds (nested, NOT IN, EXCEPT, INTERSECT, HAVING SUM, above-average, top-by-total), a tie check, a `kind`
  tag on each item. Seed 1000 items regenerated; the easy v1 set and its result are kept as `*_v1_easy`.
- Fresh re-baseline, first pass: 0.922 (3 seeds). `group_having_sum` failed 33 of 33 because the question did not say
  "list only the values" and the model added the total column, which strict column matching marks wrong. Reworded that question
  (and the "a enrollments" grammar in except/intersect). Gold SQL did not change; 29 of 200 question texts did. This was
  an ambiguity fix found after seeing base results; disclose it in the writeup.
- Fresh baseline, final items: `modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label base --sets fresh_s1000`
  (same vLLM image, H100, thinking off, temperature 0.6, seeds 0 1 2): accuracy 0.938 +/- 0.006 (0.945, 0.940, 0.930), avg 25.1 tokens.
  Weak kinds: intersect 17/39 wrong, group_having_sum 16/33, except 4/15 (failure counts over 3 seeds, first 50 failures kept per seed).
  Only about 6 points of headroom on fresh items, so a gain there will be small; Spider dev (0.649) is the main eval.
- Next: Phase 3, training data (needs the user's choice of generator model and budget on OpenRouter or Nebius).

