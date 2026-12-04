"""Sample several answers per prompt from a served model and score them: the dataset Halo's offline GRPO reads.

  python sample_groups.py --items items.jsonl --model m --base-url http://localhost:8000/v1 --n 8 --out groups.jsonl
Writes groups.jsonl (prompt, completions, rewards: the three columns the trainer reads) and groups_meta.jsonl
(id, labels, rewards per group, for inspecting samples and finding reward hacks).
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from prompts import build_messages
from reward import grade, sql_reward
from run_eval import load_items


def sample_group(client, args, item):
    messages = build_messages(item["db_path"], item["question"])
    resp = client.chat.completions.create(
        model=args.model, messages=messages, n=args.n, temperature=args.temperature, max_tokens=args.max_tokens,
        seed=args.seed, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    replies = [c.message.content or "" for c in resp.choices]
    return messages, replies, [sql_reward(item["db_path"], r, item["gold_sql"]) for r in replies], \
        [grade(item["db_path"], r, item["gold_sql"]) for r in replies]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = load_items(args.items)
    client = OpenAI(base_url=args.base_url, api_key="none")
    with ThreadPoolExecutor(args.workers) as pool:
        groups = list(pool.map(lambda it: sample_group(client, args, it), items))
    out = Path(args.out)
    with open(out, "w") as f, open(out.with_name(out.stem + "_meta.jsonl"), "w") as meta:
        for item, (messages, replies, rewards, labels) in zip(items, groups):
            f.write(json.dumps({"prompt": messages, "rewards": rewards,
                                "completions": [[{"role": "assistant", "content": r}] for r in replies]}) + "\n")
            meta.write(json.dumps({"id": item["id"], "labels": labels, "rewards": rewards}) + "\n")
    labels = Counter(lab for g in groups for lab in g[3])
    mixed = sum(len(set(g[2])) > 1 for g in groups)
    print(json.dumps({"groups": len(groups), "labels": dict(labels), "mixed_groups": mixed,
                      "mean_reward": sum(sum(g[2]) for g in groups) / (len(groups) * args.n)}))


if __name__ == "__main__":
    main()
