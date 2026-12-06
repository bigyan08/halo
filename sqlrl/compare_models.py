"""Table of saved eval results across models: accuracy per set, average tokens, replies with no SQL block, and the
paired bootstrap difference against a reference model on Spider dev and BIRD.

  python compare_models.py SPEC.json [--results DIR]
SPEC.json: {"reference": name, "models": [{"name", "params_b", "spider_dev", "fresh", "bird", "test_suite"?}]} with
file stems under DIR (the run_eval.py result files, saved replies needed only for the no-SQL count).
"""
import argparse
import json
import random
from pathlib import Path

from reward import CORRECT


def load(results, stem):
    path = Path(results) / f"{stem}.json"
    return json.load(open(path)) if stem and path.exists() else None


def per_question(result):
    acc = {}
    for run in result["runs"]:
        for item_id, label, *_ in run["per_item"]:
            acc.setdefault(item_id, []).append(label == CORRECT)
    return {i: sum(v) / len(v) for i, v in acc.items()}


def paired(a, b, rounds=5000):
    """Mean of b minus a over shared questions, with a 95% bootstrap interval."""
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    rng = random.Random(0)
    means = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(rounds))
    return sum(d) / len(d), means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def labels_count(result, label):
    return sum(r["labels"].get(label, 0) for r in result["runs"]) / len(result["runs"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--results", default="../../data/sqlrl/results")
    args = ap.parse_args()
    spec = json.load(open(args.spec))
    rows, ref = [], {}
    for m in spec["models"]:
        res = {k: load(args.results, m.get(k)) for k in ("spider_dev", "fresh", "bird")}
        row = {"name": m["name"], "params_b": m["params_b"], "test_suite": m.get("test_suite")}
        for k, r in res.items():
            row[k] = r["accuracy_mean"] if r else None
            row[k + "_tokens"] = r["avg_tokens_mean"] if r else None
            row[k + "_no_sql"] = labels_count(r, "no_sql") / r["n_items"] if r else None
        row["_pq"] = {k: per_question(r) for k, r in res.items() if r and "per_item" in r["runs"][0]}
        rows.append(row)
        if m["name"] == spec["reference"]:
            ref = row["_pq"]
    for row in rows:
        for k in ("spider_dev", "bird"):
            if k in row["_pq"] and k in ref:
                row[k + "_diff"] = paired(ref[k], row["_pq"][k])
        del row["_pq"]
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
