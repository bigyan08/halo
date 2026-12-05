"""Offline analysis of saved eval results (no GPU).

  python analyze_results.py bootstrap A.json B.json   # paired bootstrap over items, seeds averaged per item
  python analyze_results.py ramble RESULT.json        # taxonomy of the stored failures that ramble, and first-block check
Needs per_item in the result files (runs made after run_eval.py stored it) for bootstrap; ramble reads the stored failures.
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict

from reward import CORRECT, RAMBLE_CHARS, grade
from run_eval import load_items

SPIDER_DEV = "../../data/sqlrl/spider_dev/items.jsonl"


def accuracy_by_item(path):
    per_item = defaultdict(list)
    for run in json.load(open(path))["runs"]:
        for item_id, label, _tokens, _blocks in run["per_item"]:
            per_item[item_id].append(label == CORRECT)
    return {i: sum(v) / len(v) for i, v in per_item.items()}


def bootstrap(path_a, path_b, rounds=10000):
    a, b = accuracy_by_item(path_a), accuracy_by_item(path_b)
    diffs = [b[i] - a[i] for i in sorted(a)]
    n = len(diffs)
    rng = random.Random(0)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    print(f"{sum(a.values()) / n:.3f} -> {sum(b.values()) / n:.3f}  diff {sum(diffs) / n:+.3f}  "
          f"95% CI [{means[int(.025 * rounds)]:+.3f}, {means[int(.975 * rounds)]:+.3f}]  n={n}")


def code_blocks(text):
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S)
    return [b.strip().rstrip(";").strip() for b in re.findall(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)]


def ramble(path):
    items = {it["id"]: it for it in load_items(SPIDER_DEV)}
    failures = [x for run in json.load(open(path))["runs"] for x in run["failures"]]
    kinds, first_block_right, rambling = Counter(), 0, 0
    for x in failures:
        reply = x["reply"]
        if not (len(reply) > RAMBLE_CHARS or reply.count("```") > 2):
            continue
        rambling += 1
        blocks = code_blocks(reply)
        kinds["thinks out loud (wait/but/let me...)"] += bool(re.search(r"\bwait\b|\bhmm\b|\bbut\b|let me|actually", reply.lower()))
        kinds["cut off (unclosed block)"] += reply.count("```") % 2 == 1
        kinds["2+ code blocks"] += len(blocks) >= 2
        kinds["label " + x["label"]] += 1
        if len(blocks) >= 2:
            item = items[x["id"]]
            first_block_right += grade(item["db_path"], "```sql\n" + blocks[0] + "\n```", item["gold_sql"]) == CORRECT
    print(f"stored failures {len(failures)}, rambling {rambling}, {dict(kinds)}, first block alone correct: {first_block_right}")


if __name__ == "__main__":
    {"bootstrap": bootstrap, "ramble": ramble}[sys.argv[1]](*sys.argv[2:])
