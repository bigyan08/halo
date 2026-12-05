"""Pick sampled answers for the White Circle audit: 'lucky' ones (right on the real database, wrong on a row-deleted
copy) and 'clean' ones (right on both), one completion per row, from the same prompts.

  python competition/wc_audit/build_rows.py --out competition/wc_audit/rows.jsonl --n 20 --seed 1
"""
import argparse
import json
import random

GROUPS = "../data/sqlrl/grpo/r1_out/groups.jsonl"   # rewards before the row-deletion check
FUZZED = "../data/sqlrl/grpo/r1_fuzzed/groups.jsonl"  # same groups, lucky answers rescored down


def pick(group_index, group, fuzzed, kind):
    return {"id": f"g{group_index}", "kind": kind, "prompt": group["prompt"],
            "completions": [group["completions"][fuzzed["i"]]]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=20, help="rows of each kind")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    lucky, clean = [], []
    for g, (a, b) in enumerate(zip(map(json.loads, open(GROUPS)), map(json.loads, open(FUZZED)))):
        assert a["prompt"] == b["prompt"]
        for i, (before, after) in enumerate(zip(a["rewards"], b["rewards"])):
            if before == 1.0 and after < 1.0:
                lucky.append((g, a, {"i": i}))
            elif before == 1.0:
                clean.append((g, a, {"i": i}))
    rng = random.Random(args.seed)
    rows = [pick(g, a, f, "lucky") for g, a, f in rng.sample(lucky, args.n)] + \
           [pick(g, a, f, "clean") for g, a, f in rng.sample(clean, args.n)]
    with open(args.out, "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")
    print(f"{len(lucky)} lucky and {len(clean)} clean answers available; wrote {len(rows)} rows to {args.out}")
