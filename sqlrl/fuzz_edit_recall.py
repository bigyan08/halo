"""Edit-type recall for counterfactual database copies: which copy edit catches which near-miss query, and what it
wrongly rejects. Same mutants and truth as fuzz_recall.py; copies by delete (fuzz.py), duplicate and reverse.

  python fuzz_edit_recall.py --ts-db DIR/database --out result.json [--fuzz-dir /tmp/fuzz_edit_recall]
"""
import argparse
import itertools
import json
import shutil
import sqlite3
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from analyze_results import SPIDER_DEV
from fuzz import make_fuzzed_copies
from fuzz_recall import MUTATIONS, matches
from run_eval import load_items

EDITS = ("delete", "duplicate", "reverse")
DUPLICATE_EVERY = 4

_state = {}


def rewrite_tables(db_path, out_path, select_sql):
    """Copy the database and replace each table by select_sql(table) (constraints and indexes are dropped)."""
    shutil.copy(db_path, out_path)
    conn = sqlite3.connect(out_path)
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for table in tables:
        conn.execute(f'CREATE TABLE "{table}__new" AS {select_sql(table)}')
        conn.execute(f'DROP TABLE "{table}"')
        conn.execute(f'ALTER TABLE "{table}__new" RENAME TO "{table}"')
    conn.commit()
    conn.close()


def make_copy(db_path, out_dir, edit):
    path = Path(out_dir) / f"{Path(db_path).stem}_{edit}.sqlite"
    if path.exists():
        return str(path)
    if edit == "duplicate":
        rewrite_tables(db_path, path, lambda t: f'SELECT * FROM "{t}" UNION ALL SELECT * FROM "{t}" WHERE rowid % {DUPLICATE_EVERY} = 0')
    else:
        rewrite_tables(db_path, path, lambda t: f'SELECT * FROM "{t}" ORDER BY rowid DESC')
    return str(path)


def init(copies_by_db, ts_by_db):
    _state.update(copies=copies_by_db, ts=ts_by_db)


def check(job):
    name, db_path, sql, gold_sql, item_id = job
    try:
        if not matches(db_path, sql, gold_sql):
            return None  # the old reward would not have paid this one
        survives = {edit: all(matches(p, sql, gold_sql) for p in paths) for edit, paths in _state["copies"][db_path].items()}
        survives_suite = all(matches(p, sql, gold_sql) for p in _state["ts"][db_path])
    except ValueError:
        return None  # the gold query itself fails on some copy
    return name, survives, survives_suite, item_id


def rates(rows, caught):
    """rows: (survives dict, survives_suite) pairs; caught(survives) is True when the check rejects the mutant."""
    wrong = [r for r in rows if not r[1]]
    equivalent = [r for r in rows if r[1]]
    return {"truly_wrong": len(wrong), "recall": sum(caught(r[0]) for r in wrong) / len(wrong) if wrong else None,
            "equivalent": len(equivalent), "false_reject": sum(caught(r[0]) for r in equivalent) / len(equivalent) if equivalent else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts-db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fuzz-dir", default="/tmp/fuzz_edit_recall")
    args = ap.parse_args()
    items = load_items(SPIDER_DEV)
    copies_by_db, ts_by_db, jobs = {}, {}, []
    for it in items:
        db_path = it["db_path"]
        if db_path not in copies_by_db:
            db_id = Path(db_path).parent.name
            out_dir = Path(args.fuzz_dir) / db_id
            out_dir.mkdir(parents=True, exist_ok=True)
            copies_by_db[db_path] = {"delete": make_fuzzed_copies(db_path, out_dir),
                                     "duplicate": [make_copy(db_path, out_dir, "duplicate")],
                                     "reverse": [make_copy(db_path, out_dir, "reverse")]}
            ts_by_db[db_path] = sorted(str(p) for p in Path(args.ts_db, db_id).glob("*.sqlite"))
        for mutation in MUTATIONS:
            sql = mutation(it["gold_sql"])
            if sql and sql != it["gold_sql"]:
                jobs.append((mutation.__name__, db_path, sql, it["gold_sql"], it["id"]))
    with Pool(8, initializer=init, initargs=(copies_by_db, ts_by_db)) as pool:
        results = [r for r in pool.imap_unordered(check, jobs, chunksize=16) if r]
    combos = [c for n in (1, 2, 3) for c in itertools.combinations(EDITS, n)]
    report = defaultdict(dict)
    by_mutation = defaultdict(list)
    for name, survives, survives_suite, _ in results:
        by_mutation[name].append((survives, survives_suite))
        by_mutation["ALL"].append((survives, survives_suite))
    for name, rows in sorted(by_mutation.items()):
        report[name]["mutants_matching_real_db"] = len(rows)
        for combo in combos:
            report[name]["+".join(combo)] = rates(rows, lambda s, combo=combo: any(not s[e] for e in combo))
    for combo in combos:
        print("+".join(combo), report["ALL"]["+".join(combo)])
    json.dump({"mutants_generated": len(jobs), "by_mutation": report,
               "rows": [[name, item_id, survives, survives_suite] for name, survives, survives_suite, item_id in results]},
              open(args.out, "w"))


if __name__ == "__main__":
    main()
