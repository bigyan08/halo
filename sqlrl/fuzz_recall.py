"""Recall test for the row-deleted copies (sqlrl/fuzz.py): mutate gold queries into near-miss queries and count how
many of the ones that still match on the real data the copies catch, with the official test-suite databases as truth.

  python fuzz_recall.py --ts-db DIR/database --out result.json [--fuzz-dir /tmp/fuzz_recall]
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from analyze_results import SPIDER_DEV
from fuzz import make_fuzzed_copies
from reward import CORRECT, grade
from run_eval import load_items


def sub_first(pattern, repl, sql):
    new, n = re.subn(pattern, repl, sql, count=1, flags=re.I)
    return new if n else None


def limit_plus(sql):
    return sub_first(r"\blimit (\d+)", lambda m: f"LIMIT {int(m.group(1)) + 1}", sql)


def order_flip(sql):
    if re.search(r"\bdesc\b", sql, re.I):
        return sub_first(r"\bdesc\b", "ASC", sql)
    if re.search(r"\basc\b", sql, re.I):
        return sub_first(r"\basc\b", "DESC", sql)
    return sub_first(r"(order by [\w.]+)", r"\1 DESC", sql)


def strict_to_loose(sql):
    return sub_first(r"(?<![<>!=])([<>])(?!=) ", r"\1= ", sql)


def loose_to_strict(sql):
    return sub_first(r"([<>])= ", r"\1 ", sql)


def and_to_or(sql):
    return sub_first(r"\band\b", "OR", sql)


def drop_distinct(sql):
    return sub_first(r"\bdistinct\s+", "", sql)


def add_distinct(sql):
    return None if re.search(r"\bdistinct\b", sql, re.I) else sub_first(r"\bselect ", "SELECT DISTINCT ", sql)


def count_distinct(sql):
    return sub_first(r"count\((?!\*|distinct)([^)]+)\)", r"COUNT(DISTINCT \1)", sql)


def max_to_min(sql):
    return sub_first(r"\bmax\(", "MIN(", sql) or sub_first(r"\bmin\(", "MAX(", sql)


def sum_to_avg(sql):
    return sub_first(r"\bsum\(", "AVG(", sql) or sub_first(r"\bavg\(", "SUM(", sql)


def drop_last_condition(sql):
    m = list(re.finditer(r"\sand\s+[^()]*?(?=\s(?:group by|order by|limit|intersect|union|except)\b|$)", sql, re.I))
    return sql[:m[-1].start()] + sql[m[-1].end():] if m else None


def shift_constant(sql):
    return sub_first(r"(?<=[<>=] )(\d+)(?!\.)", lambda m: str(int(m.group(1)) + 1), sql)


def join_to_left(sql):
    return None if re.search(r"\bleft join\b", sql, re.I) else sub_first(r"\bjoin\b", "LEFT JOIN", sql)


MUTATIONS = [limit_plus, order_flip, strict_to_loose, loose_to_strict, and_to_or, drop_distinct, add_distinct,
             count_distinct, max_to_min, sum_to_avg, drop_last_condition, shift_constant, join_to_left]

_state = {}


def init(fuzz_by_db, ts_by_db):
    _state.update(fuzz=fuzz_by_db, ts=ts_by_db)


def matches(db_path, sql, gold_sql):
    return grade(db_path, sql, gold_sql) == CORRECT


def check(job):
    name, db_path, sql, gold_sql = job
    try:
        if not matches(db_path, sql, gold_sql):
            return None  # the old reward would not have paid this one
        survives_copies = all(matches(f, sql, gold_sql) for f in _state["fuzz"][db_path])
        survives_suite = all(matches(p, sql, gold_sql) for p in _state["ts"][db_path])
    except ValueError:
        return None  # the gold query itself fails on some test-suite database
    return name, survives_copies, survives_suite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts-db", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fuzz-dir", default="/tmp/fuzz_recall")
    args = ap.parse_args()
    items = load_items(SPIDER_DEV)
    fuzz_by_db, ts_by_db, jobs = {}, {}, []
    for it in items:
        db_path = it["db_path"]
        if db_path not in fuzz_by_db:
            db_id = Path(db_path).parent.name
            fuzz_by_db[db_path] = make_fuzzed_copies(db_path, Path(args.fuzz_dir) / db_id)
            ts_by_db[db_path] = sorted(str(p) for p in Path(args.ts_db, db_id).glob("*.sqlite"))
        for mutation in MUTATIONS:
            sql = mutation(it["gold_sql"])
            if sql and sql != it["gold_sql"]:
                jobs.append((mutation.__name__, db_path, sql, it["gold_sql"]))
    with Pool(8, initializer=init, initargs=(fuzz_by_db, ts_by_db)) as pool:
        results = [r for r in pool.imap_unordered(check, jobs, chunksize=16) if r]
    cells = defaultdict(Counter)
    for name, survives_copies, survives_suite in results:
        for key in (name, "ALL"):
            cells[key][("equivalent" if survives_suite else "wrong", "kept" if survives_copies else "caught")] += 1
    report = {}
    for key, c in sorted(cells.items()):
        wrong = c[("wrong", "kept")] + c[("wrong", "caught")]
        equivalent = c[("equivalent", "kept")] + c[("equivalent", "caught")]
        report[key] = {"mutants_matching_real_db": wrong + equivalent, "truly_wrong": wrong,
                       "recall": c[("wrong", "caught")] / wrong if wrong else None,
                       "equivalent": equivalent, "false_reject": c[("equivalent", "caught")] / equivalent if equivalent else None}
        print(key, report[key])
    json.dump({"mutants_generated": len(jobs), "by_mutation": report}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
