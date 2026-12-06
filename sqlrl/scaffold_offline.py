"""Offline test of two scaffold steps on saved eval replies: identifier repair and an execution vote over seeds.

  python scaffold_offline.py RESULT.json ITEMS.jsonl DB_ROOT [--out OUT.json]
RESULT.json holds saved replies (run_eval.py --save-replies); DB_ROOT holds dev_databases/<db>/<db>.sqlite.
"""
import argparse
import difflib
import json
import os
import re
import sqlite3
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("SQLRL_SQL_TIMEOUT", "30")
from reward import CORRECT, _norm_rows, extract_sql, result_key, run_sql  # noqa: E402

MIN_SIMILARITY = 0.8
MAX_ROUNDS = 5
GOLD_TIMEOUT = 300
NO_COLUMN = re.compile(r"no such column: ([^\s]+)")


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def real_columns(db_path):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    names = set()
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        names.update(row[1] for row in conn.execute(f'PRAGMA table_info("{table}")'))
    conn.close()
    return sorted(names)


def closest_column(unknown, columns):
    """The one real column most similar to the unknown name, or None if none is close enough or two tie."""
    key = normalize(unknown.split(".")[-1])
    scored = sorted(((difflib.SequenceMatcher(None, key, normalize(c)).ratio(), c) for c in columns), reverse=True)
    if not scored or scored[0][0] < MIN_SIMILARITY or (len(scored) > 1 and scored[1][0] == scored[0][0]):
        return None
    return scored[0][1]


def run_with_error(db_path, sql):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.execute(f"EXPLAIN {sql}")
        return None
    except sqlite3.Error as e:
        return str(e)
    finally:
        conn.close()


def repair(db_path, sql):
    """Returns (sql, number of names replaced)."""
    columns, replaced = real_columns(db_path), 0
    for _ in range(MAX_ROUNDS):
        error = run_with_error(db_path, sql)
        match = NO_COLUMN.search(error or "")
        if not match:
            break
        raw = match.group(1).strip("`\"[]'")
        real = closest_column(raw, columns)
        if real is None:
            break
        pattern = r"[`\"\[]?" + re.escape(raw.split(".")[-1]) + r"[`\"\]]?"
        fixed = re.sub(pattern, '"' + real + '"', sql)
        if fixed == sql:
            break
        sql, replaced = fixed, replaced + 1
    return sql, replaced


def vote(db_path, sqls):
    keys = [result_key(db_path, s) for s in sqls]
    counts = Counter(k for k in keys if k is not None)
    if counts:
        key, n = counts.most_common(1)[0]
        if n >= 2:
            return sqls[keys.index(key)]
    return sqls[0]


def is_correct(db_path, sql, gold_rows, ordered):
    """Same rule as reward.grade, against a gold answer computed once."""
    tables_read = set()
    rows = run_sql(db_path, sql, tables_read=tables_read) if sql else None
    return rows is not None and bool(tables_read) and _norm_rows(rows, ordered) == _norm_rows(gold_rows, ordered)


def work(args):
    item, replies = args
    db = item["db_path"]
    raw = [extract_sql(r) for r in replies]
    fixed = [repair(db, s) for s in raw]
    gold_rows = run_sql(db, item["gold_sql"], timeout=GOLD_TIMEOUT)
    if gold_rows is None:
        raise ValueError(f"gold query failed: {item['id']}")
    ordered = "order by" in item["gold_sql"].lower()
    label = lambda s: is_correct(db, s, gold_rows, ordered)  # noqa: E731
    return {
        "id": item["id"],
        "raw": [label(s) for s in raw],
        "repair": [label(s) for s, _ in fixed],
        "changed": [n > 0 for _, n in fixed],
        "vote": label(vote(db, raw)),
        "repair_vote": label(vote(db, [s for s, _ in fixed])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("items")
    ap.add_argument("db_root")
    ap.add_argument("--out", default="scaffold_offline.json")
    args = ap.parse_args()
    runs = json.load(open(args.result))["runs"]
    by_id = [{rid: rep for rid, rep in run["replies"]} for run in runs]
    items = []
    for line in Path(args.items).read_text().splitlines():
        item = json.loads(line)
        item["db_path"] = str(Path(args.db_root) / item["db_path"])
        items.append(item)
    jobs = [(it, [r[it["id"]] for r in by_id]) for it in items]
    with Pool(10) as pool:
        rows = pool.map(work, jobs, chunksize=8)
    n, seeds = len(rows), len(runs)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    summary = {
        "n": n,
        "raw_single_seed": [mean([r["raw"][s] for r in rows]) for s in range(seeds)],
        "repair_single_seed": [mean([r["repair"][s] for r in rows]) for s in range(seeds)],
        "replies_changed_by_repair": sum(c for r in rows for c in r["changed"]),
        "changed_and_correct": sum(c and ok for r in rows for c, ok in zip(r["changed"], r["repair"])),
        "changed_and_was_correct": sum(c and ok for r in rows for c, ok in zip(r["changed"], r["raw"])),
        "vote": mean([r["vote"] for r in rows]),
        "repair_vote": mean([r["repair_vote"] for r in rows]),
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
