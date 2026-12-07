"""Rewrite Spider-style T1/T2 aliases to table names in SFT rows, keeping a rewrite only when it returns the same
result as the original on the row's real database. Self-joins and an alias reused for two tables are left alone.

  python dealias_sql.py --train sft/train.jsonl --provenance sft/provenance.jsonl --spider-train train_spider/items.jsonl --out DIR
"""
import argparse
import json
import re
from pathlib import Path

from reward import result_key
from run_eval import load_items

ALIASED_TABLE = re.compile(r"\b(FROM|JOIN)\s+([A-Za-z_]\w*)\s+(?:AS\s+)?(T\d+)\b", re.I)
FENCE = re.compile(r"^```sql\n(.*)\n```$", re.S)


def dealias(sql):
    """The query with every T<n> alias replaced by its table name, or the query unchanged when that is not safe."""
    found = ALIASED_TABLE.findall(sql)
    tables = [table for _, table, _ in found]
    aliases = [alias.upper() for _, _, alias in found]
    if not found or len(set(tables)) != len(tables) or len(set(aliases)) != len(aliases):
        return sql
    out = sql
    for _, table, alias in found:
        out = re.sub(rf"\b{alias}\.", f"{table}.", out, flags=re.I)
        out = re.sub(rf"\s+(?:AS\s+)?{alias}\b(?!\.)", "", out, flags=re.I)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--provenance", required=True)
    ap.add_argument("--spider-train", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    db_of = {it["id"]: it["db_path"] for it in load_items(args.spider_train)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"spider_rows": 0, "had_alias": 0, "rewritten": 0, "rejected_not_equal": 0, "left_self_join_or_reuse": 0}
    with open(out / "train.jsonl", "w") as dst:
        for line, prov_line in zip(open(args.train), open(args.provenance)):
            row, prov = json.loads(line), json.loads(prov_line)
            if prov["source"] == "spider_train":
                stats["spider_rows"] += 1
                original = FENCE.match(row["messages"][-1]["content"]).group(1)
                if re.search(r"\bT\d+\.", original, re.I):
                    stats["had_alias"] += 1
                    new = dealias(original)
                    if new == original:
                        stats["left_self_join_or_reuse"] += 1
                    else:
                        db = db_of[prov["orig_id"]]
                        key = result_key(db, new)
                        if key is not None and key == result_key(db, original):
                            row["messages"][-1]["content"] = f"```sql\n{new}\n```"
                            stats["rewritten"] += 1
                        else:
                            stats["rejected_not_equal"] += 1
            dst.write(json.dumps(row) + "\n")
    (out / "report.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
