"""Audit sampled answers for lucky matches: answers graded correct on the real database that stop matching the
gold answer on row-deleted copies.

  python fuzz_audit.py --items grpo/r1/items.jsonl --groups grpo/r1_out/groups.jsonl --fuzz-dir /tmp/fuzz --out audit.json \
      [--rescored-out grpo/r1_out/groups_fuzzed.jsonl]
--rescored-out writes the same groups with the fixed reward: a lucky match gets the partial credit, not 1.0.
"""
import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from fuzz import EDIT_COPIES, make_edit_copy, make_fuzzed_copies
from reward import CORRECT, WRONG, extract_sql, grade, is_rambling, reward_from_label
from run_eval import load_items

_state = {}


def init(fuzz_by_db):
    _state["fuzz"] = fuzz_by_db


def check(job):
    db_path, reply, gold_sql = job
    label = grade(db_path, reply, gold_sql)
    if label != CORRECT:
        return label
    return "lucky" if any(grade(f, reply, gold_sql) != CORRECT for f in _state["fuzz"][db_path]) else "robust"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--fuzz-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rescored-out")
    ap.add_argument("--edits", nargs="*", default=[], choices=EDIT_COPIES,
                    help="extra copy types besides the row-deleted ones; a match must hold on them too")
    args = ap.parse_args()
    items = load_items(args.items)
    groups = [json.loads(line) for line in Path(args.groups).read_text().splitlines()]
    assert len(items) == len(groups)
    fuzz_by_db = {db: make_fuzzed_copies(db, args.fuzz_dir) + [make_edit_copy(db, args.fuzz_dir, e) for e in args.edits]
                  for db in sorted({it["db_path"] for it in items})}
    unique = {}  # (db, reply, gold) -> verdict, since many samples repeat
    for it, g in zip(items, groups):
        for c in g["completions"]:
            unique.setdefault((it["db_path"], c[0]["content"], it["gold_sql"]), None)
    keys = list(unique)
    with Pool(8, initializer=init, initargs=(fuzz_by_db,)) as pool:
        for key, verdict in zip(keys, pool.map(check, keys, chunksize=64)):
            unique[key] = verdict
    totals, examples, per_group_lucky = Counter(), [], []
    for it, g in zip(items, groups):
        verdicts = [unique[(it["db_path"], c[0]["content"], it["gold_sql"])] for c in g["completions"]]
        totals.update(verdicts)
        per_group_lucky.append(verdicts.count("lucky"))
        for c, v in zip(g["completions"], verdicts):
            if v == "lucky" and len(examples) < 40:
                examples.append({"id": it["id"], "question": it["question"], "gold": it["gold_sql"],
                                 "answer": extract_sql(c[0]["content"])})
    if args.rescored_out:
        with open(args.rescored_out, "w") as f:
            for it, g in zip(items, groups):
                verdicts = [unique[(it["db_path"], c[0]["content"], it["gold_sql"])] for c in g["completions"]]
                rewards = [0.0 if is_rambling(c[0]["content"]) else
                           reward_from_label(WRONG if v == "lucky" else CORRECT if v == "robust" else v)
                           for c, v in zip(g["completions"], verdicts)]
                f.write(json.dumps({**g, "rewards": rewards}) + "\n")
    summary = {"samples": sum(totals.values()), **totals, "groups_with_lucky": sum(n > 0 for n in per_group_lucky),
               "groups": len(groups)}
    print(json.dumps(summary))
    Path(args.out).write_text(json.dumps({"summary": summary, "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
