"""Share of an eval's correct answers that stop matching on counterfactual copies of their database.

  python lucky_share.py RESULT.json [--items ITEMS.jsonl] [--fuzz-dir DIR]
RESULT.json holds saved replies. Prints, over all seeds: answers correct on the real database, and how many of them fail
a row-deleted copy, the duplicate-row copy, or either.
"""
import argparse
import json
from collections import Counter
from multiprocessing import Pool

from analyze_results import SPIDER_DEV
from fuzz import make_edit_copy, make_fuzzed_copies
from reward import CORRECT, grade
from run_eval import load_items

_state = {}


def init(copies):
    _state["copies"] = copies


def check(job):
    db_path, reply, gold = job
    if grade(db_path, reply, gold) != CORRECT:
        return "not_correct"
    deleted = _state["copies"][db_path]["delete"]
    dup = _state["copies"][db_path]["duplicate"]
    fails_delete = any(grade(p, reply, gold) != CORRECT for p in deleted)
    fails_dup = grade(dup, reply, gold) != CORRECT
    return "both" if fails_delete and fails_dup else "delete_only" if fails_delete else "duplicate_only" if fails_dup else "robust"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--items", default=SPIDER_DEV)
    ap.add_argument("--fuzz-dir", default="/tmp/lucky_share")
    args = ap.parse_args()
    items = {it["id"]: it for it in load_items(args.items)}
    copies = {it["db_path"]: None for it in items.values()}
    for db in copies:
        folder = args.fuzz_dir + "/" + str(abs(hash(db)) % 10**8)
        copies[db] = {"delete": make_fuzzed_copies(db, folder), "duplicate": make_edit_copy(db, folder, "duplicate")}
    jobs = [(items[rid]["db_path"], reply, items[rid]["gold_sql"]) for run in json.load(open(args.result))["runs"] for rid, reply in run["replies"]]
    with Pool(8, initializer=init, initargs=(copies,)) as pool:
        verdicts = Counter(pool.map(check, jobs, chunksize=32))
    correct = sum(v for k, v in verdicts.items() if k != "not_correct")
    print(json.dumps({"answers": len(jobs), "correct_on_real_db": correct, **{k: v for k, v in verdicts.items() if k != "not_correct"},
                      "fails_delete_share": (verdicts["delete_only"] + verdicts["both"]) / correct,
                      "fails_duplicate_share": (verdicts["duplicate_only"] + verdicts["both"]) / correct,
                      "fails_either_share": 1 - verdicts["robust"] / correct}))


if __name__ == "__main__":
    main()
