# sqlrl: text-to-SQL eval + reward (Halo competition, ft-hf track)

Everything here runs on a laptop (CPU only). Only training needs a Hopper/Blackwell GPU.

## Files
- `reward.py`          execution reward (also used as the GRPO reward). `partial_credit=0` gives the binary version.
- `prompts.py`         the one prompt format. Use it for training AND eval.
- `run_eval.py`        one command to score a model (3 seeds, accuracy, avg tokens, failures saved).
- `make_fresh_items.py` makes brand new databases + questions from a seed (the "fresh items" generator).
- `prep_spider.py`     converts Spider dev into the same items format.

## Quick start
    python make_fresh_items.py --seed 1000 --n-dbs 20 --per-db 10 --out data/fresh_s1000
    python run_eval.py --items data/fresh_s1000/items.jsonl --model __gold__   # must be 100%
    python run_eval.py --items data/fresh_s1000/items.jsonl --model __bad__    # must be ~0%

    pip install openai
    export OPENROUTER_API_KEY=...
    python run_eval.py --items data/fresh_s1000/items.jsonl --model qwen/qwen3-4b \
        --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY --no-think

## Notes
- Use the same sampling settings and the same thinking on/off setting for base and trained model.
- Training seeds and eval seeds: keep fresh-item seeds (e.g. 1000+) out of anything used for training data.
- Known weak spots to fix during GRPO (this is your writeup story): returning constants (already blocked by the
  FROM check), lucky matches on tiny databases (next step: also run each query on fuzzed copies of the db).

## Tests
    pip install -r requirements.txt
    python -m pytest test_reward.py
