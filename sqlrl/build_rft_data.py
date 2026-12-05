"""Rejection-sampling SFT rows from sampled GRPO groups: keep only answers that are correct (reward 1.0, so also on the
row-deleted copies), have exactly one code block and are short. Prompts where the model rambled in at least one of its
8 samples give up to --per-rambled rows, the others --per-clean, so the rows show the clean answer for the prompts it fails on.

  python build_rft_data.py --groups data/sqlrl/grpo/r2_fuzzed/groups.jsonl --out data/sqlrl/rft --seed 0
"""
import argparse
import json
import random
from pathlib import Path

from reward import is_rambling


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-rambled", type=int, default=2)
    ap.add_argument("--per-clean", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows, n_rambled_prompts, n_groups, n_rows_rambled = [], 0, 0, 0
    for line in Path(args.groups).read_text().splitlines():
        group = json.loads(line)
        n_groups += 1
        replies = [c[0]["content"] for c in group["completions"]]
        rambled = any(is_rambling(r) for r in replies)
        good = sorted({r for r, reward in zip(replies, group["rewards"])
                       if reward == 1.0 and r.count("```") == 2 and not is_rambling(r)})
        n_rambled_prompts += rambled
        for reply in rng.sample(good, min(len(good), args.per_rambled if rambled else args.per_clean)):
            rows.append({"id": len(rows), "messages": group["prompt"] + [{"role": "assistant", "content": reply}]})
            n_rows_rambled += rambled
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"groups": n_groups, "prompts_with_a_ramble": n_rambled_prompts, "rows": len(rows),
                      "rows_from_rambled_prompts": n_rows_rambled}))


if __name__ == "__main__":
    main()
