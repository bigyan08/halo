"""Score saved replies with the official test-suite scorer (Zhong et al. 2020, taoyds/test-suite-sql-eval).

  python sqlrl/test_suite_eval.py RESULT.json --repo DIR --db DIR [--runs 0,1,2]
RESULT.json must hold saved replies (run_eval.py --save-replies). Prints test-suite accuracy per seed on our 961 questions.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from reward import extract_sql
from analyze_results import SPIDER_DEV
from run_eval import load_items


def one_line(sql):
    return re.sub(r"\s+", " ", sql or "SELECT 1").strip()


def score_run(run, items, repo, db):
    with tempfile.TemporaryDirectory() as tmp:
        gold, pred = Path(tmp, "gold.txt"), Path(tmp, "pred.txt")
        gold_lines, pred_lines = [], []
        for item_id, reply in run["replies"]:
            item = items[item_id]
            db_id = Path(item["db_path"]).parent.name
            gold_lines.append(f"{one_line(item['gold_sql'])}\t{db_id}")
            pred_lines.append(one_line(extract_sql(reply)))
        gold.write_text("\n".join(gold_lines) + "\n")
        pred.write_text("\n".join(pred_lines) + "\n")
        out = subprocess.run(
            [sys.executable, str(Path(repo, "evaluation.py")), "--gold", str(gold), "--pred", str(pred),
             "--db", db, "--table", str(Path(repo, "tables.json")), "--etype", "exec"],
            capture_output=True, text=True, cwd=repo, check=True).stdout
    return float(re.search(r"^execution\s.*?([0-9.]+)\s*$", out, re.M).group(1))  # the "all" column is last


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--runs", default="0,1,2")
    args = parser.parse_args()
    items = {it["id"]: it for it in load_items(SPIDER_DEV)}
    runs = json.load(open(args.result))["runs"]
    scores = [score_run(runs[int(i)], items, args.repo, args.db) for i in args.runs.split(",")]
    print(f"{args.result}: test-suite accuracy per seed {scores}, mean {sum(scores) / len(scores):.3f}")
