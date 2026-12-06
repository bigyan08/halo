"""Where do BIRD no-hint answers go wrong? Reads one saved result (replies kept), re-runs each reply and its gold
query on the real database, and sorts every question into: correct; error (by message); wrong but runs, split by
whether the reply reads the same tables, the same columns, and returns the same number of columns and rows as gold.
Also splits accuracy by whether the gold query touches a column whose name is not a plain word.

  python bird_diagnose.py RESULT.json --items items_nohint.jsonl --db-root DIR [--run 0]
"""
import argparse
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

from reward import extract_sql

PLAIN = re.compile(r"^[A-Za-z0-9_]+$")


def execute(db_path, sql, timeout):
    """(rows, tables, columns, error) of one read-only run."""
    tables, columns = set(), set()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")

    def authorize(action, a1, a2, db, src):
        if action == sqlite3.SQLITE_ATTACH:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ:
            tables.add(a1)
            columns.add((a1, a2))
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)
    start = time.time()
    conn.set_progress_handler(lambda: int(time.time() - start > timeout), 10000)
    try:
        cur = conn.execute(sql)
        return cur.fetchmany(10000), cur.description, tables, columns, None
    except Exception as exc:
        return None, None, tables, columns, str(exc)
    finally:
        conn.close()


def error_kind(message):
    for key in ("no such column", "no such table", "syntax error", "ambiguous column", "incomplete input"):
        if key in message:
            return key
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--items", required=True)
    ap.add_argument("--db-root", required=True)
    ap.add_argument("--run", type=int, default=0)
    args = ap.parse_args()
    items = {i["id"]: i for i in map(json.loads, open(args.items))}
    run = json.load(open(args.result))["runs"][args.run]
    buckets, no_column, messy_acc = Counter(), Counter(), {True: [0, 0], False: [0, 0]}
    replies = dict(run["replies"])
    for item_id, label in ((row[0], row[1]) for row in run["per_item"]):
        reply, item = replies[item_id], items[item_id]
        db = str(Path(args.db_root) / item["db_path"])
        g_rows, g_desc, g_tables, g_cols, _ = execute(db, item["gold_sql"], 300)
        messy = any(not PLAIN.match(c) for _, c in g_cols if c)
        messy_acc[messy][0] += label == "correct"
        messy_acc[messy][1] += 1
        if label == "correct":
            buckets["correct"] += 1
            continue
        sql = extract_sql(reply)
        if not sql:
            buckets["no sql"] += 1
            continue
        rows, desc, tables, cols, err = execute(db, sql, 30)
        if err is not None:
            buckets["error: " + error_kind(err)] += 1
            if "no such column" in err:
                no_column[messy] += 1
            continue
        parts = ["wrong, runs:"]
        parts.append("same tables" if tables == g_tables else "other tables")
        parts.append("same columns" if cols == g_cols else "other columns")
        parts.append("same width" if len(desc) == len(g_desc) else "other width")
        parts.append("same row count" if len(rows) == len(g_rows) else "other row count")
        buckets[" / ".join(parts)] += 1
    total = sum(buckets.values())
    for key, n in buckets.most_common():
        print(f"{n:5d} {n / total:6.1%}  {key}")
    print("no-such-column errors, by whether the gold query uses a non-plain column name:", dict(no_column))
    for messy, (c, n) in messy_acc.items():
        print(f"gold touches a non-plain column name: {messy}: {c}/{n} = {c / n:.3f}")


if __name__ == "__main__":
    main()
