"""Per saved BIRD result: share of no-such-column errors, share of replies using T1/T2-style aliases, and the
no-such-column rate with and without them.  python alias_check.py RESULT.json ... (seed 0, replies saved)"""
import json
import re
import sys
from pathlib import Path

from bird_diagnose import execute
from reward import extract_sql

ITEMS = "../../data/sqlrl/bird/items_nohint.jsonl"
ROOT = Path("../../data/bird_dl/ex/dev_20240627/dbs")
ALIAS = re.compile(r"\bAS\s+T\d\b|\b[Tt]\d\.", re.I)

items = {i["id"]: i for i in map(json.loads, map(str.strip, open(ITEMS)))}
for path in sys.argv[1:]:
    run = json.load(open(path))["runs"][0]
    replies = dict(run["replies"])
    n = col = alias = alias_col = noalias_col = correct = 0
    for item_id, label, *_ in run["per_item"]:
        n += 1
        correct += label == "correct"
        sql = extract_sql(replies[item_id]) or ""
        uses = bool(ALIAS.search(sql))
        alias += uses
        no_col = False
        if label == "error" and sql:
            no_col = "no such column" in (execute(str(ROOT / items[item_id]["db_path"]), sql, 30)[4] or "")
        col += no_col
        alias_col += no_col and uses
        noalias_col += no_col and not uses
    print(f"{Path(path).stem:42s} correct {correct / n:.3f}  no-such-column {col / n:.3f}  T-alias use {alias / n:.3f}  "
          f"no-col rate with alias {alias_col / max(alias, 1):.3f} without {noalias_col / max(n - alias, 1):.3f}")
