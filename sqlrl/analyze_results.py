"""Offline analysis of saved eval results (no GPU).

  python analyze_results.py bootstrap A.json B.json   # paired bootstrap over items, seeds averaged per item
  python analyze_results.py ramble RESULT.json        # taxonomy of the stored failures that ramble, and first-block check
  python analyze_results.py robust RESULT.json FUZZ_DIR  # accuracy that must also hold on row-deleted copies; needs saved replies
  python analyze_results.py colorder RESULT.json       # accuracy when a different column order also counts (as the official test-suite scorer does)
Needs per_item in the result files (runs made after run_eval.py stored it) for bootstrap; ramble reads the stored failures.
"""
import json
import random
from itertools import permutations
from multiprocessing import Pool
import re
import sys
from collections import Counter, defaultdict

from fuzz import make_fuzzed_copies
from reward import CORRECT, RAMBLE_CHARS, WRONG, _norm_rows, extract_sql, grade, run_sql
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


def same_up_to_column_order(db_path, reply, gold_sql, max_cols=5):
    """True if the answer equals the gold result after permuting its columns (same row-order rule as grade)."""
    pred_rows, gold_rows = run_sql(db_path, extract_sql(reply)), run_sql(db_path, gold_sql)
    if not pred_rows or not gold_rows or len(pred_rows[0]) != len(gold_rows[0]) or len(pred_rows[0]) > max_cols:
        return False
    ordered = "order by" in gold_sql.lower()
    gold = _norm_rows(gold_rows, ordered)
    return any(_norm_rows([tuple(row[i] for i in perm) for row in pred_rows], ordered) == gold
               for perm in permutations(range(len(pred_rows[0]))))


def colorder(path):
    items = {it["id"]: it for it in load_items(SPIDER_DEV)}
    plain, loose = [], []
    for run in json.load(open(path))["runs"]:
        labels = [(items[i], reply, grade(items[i]["db_path"], reply, items[i]["gold_sql"])) for i, reply in run["replies"]]
        correct = sum(label == CORRECT for _, _, label in labels)
        rescued = sum(label == WRONG and same_up_to_column_order(it["db_path"], reply, it["gold_sql"]) for it, reply, label in labels)
        plain.append(correct / len(labels))
        loose.append((correct + rescued) / len(labels))
    print(f"strict {sum(plain) / len(plain):.3f}  column order ignored {sum(loose) / len(loose):.3f}  "
          f"(per seed strict {[round(x, 3) for x in plain]}, loose {[round(x, 3) for x in loose]})")


_fuzz = {}


def init_fuzz(fuzz_by_db):
    _fuzz.update(fuzz_by_db)


def is_robust(job):
    db_path, reply, gold_sql = job
    return all(grade(f, reply, gold_sql) == CORRECT for f in _fuzz[db_path])


def robust(path, fuzz_dir):
    """Per seed: plain accuracy, accuracy that must also match on every row-deleted copy, and the share of correct answers lost."""
    items = {it["id"]: it for it in load_items(SPIDER_DEV)}
    fuzz_by_db = {db: make_fuzzed_copies(db, fuzz_dir) for db in sorted({it["db_path"] for it in items.values()})}
    plain, strict = [], []
    with Pool(8, initializer=init_fuzz, initargs=(fuzz_by_db,)) as pool:
        for run in json.load(open(path))["runs"]:
            rows = [(items[i], reply) for i, reply in run["replies"]]
            correct = [(it, reply) for it, reply in rows if grade(it["db_path"], reply, it["gold_sql"]) == CORRECT]
            kept = pool.map(is_robust, [(it["db_path"], reply, it["gold_sql"]) for it, reply in correct], chunksize=32)
            plain.append(len(correct) / len(rows))
            strict.append(sum(kept) / len(rows))
    mean = lambda v: sum(v) / len(v)
    print(f"plain {mean(plain):.3f}  robust {mean(strict):.3f}  lucky share of correct answers {1 - mean(strict) / mean(plain):.1%}  "
          f"(per seed plain {[round(x, 3) for x in plain]}, robust {[round(x, 3) for x in strict]})")


if __name__ == "__main__":
    {"bootstrap": bootstrap, "ramble": ramble, "robust": robust, "colorder": colorder}[sys.argv[1]](*sys.argv[2:])
