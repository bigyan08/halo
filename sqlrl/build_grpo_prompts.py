"""Pick GRPO training prompts from the rows that made it into the SFT set (so the overlap filtering against
dev and fresh items already applies). Writes items.jsonl in the layout run_eval.py reads.

  python build_grpo_prompts.py --data ../../data/sqlrl --name debug --n-spider 100 --n-synth 100
"""
import argparse
import json
import random
from pathlib import Path


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def pick(provenance, items_by_id, source, n, rng):
    ids = sorted(p["orig_id"] for p in provenance if p["source"] == source)
    chosen = rng.sample(ids, n)
    return [items_by_id[i] for i in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the data/sqlrl folder")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-spider", type=int, required=True)
    ap.add_argument("--n-synth", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data = Path(args.data)
    provenance = read_jsonl(data / "sft" / "provenance.jsonl")
    items_by_id = {it["id"]: it for f in ("train_spider", "synth_full") for it in read_jsonl(data / f / "items.jsonl")}
    rng = random.Random(args.seed)
    rows = pick(provenance, items_by_id, "spider_train", args.n_spider, rng) + \
        pick(provenance, items_by_id, "synthetic", args.n_synth, rng)
    out = data / "grpo" / args.name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w") as f:
        for it in rows:
            # one folder deeper than the other sets: data/sqlrl/grpo/<name>/
            f.write(json.dumps({**it, "db_path": "../" + it["db_path"]}) + "\n")
    print(f"wrote {len(rows)} prompts to {out / 'items.jsonl'}")


if __name__ == "__main__":
    main()
