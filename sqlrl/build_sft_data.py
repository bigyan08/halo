"""Assemble the SFT dataset: Spider train + verified synthetic rows, minus anything too close to the eval sets.
Writes train.jsonl (chat messages, what Halo trains on), provenance.jsonl (one line per kept row: source, generator,
verifiers) and report.json (how many rows each rule removed).

  python build_sft_data.py --spider-train T/items.jsonl --synthetic S/items.jsonl --dev-json spider/dev.json \
      --fresh F1/items.jsonl F2/items.jsonl --out data/sft
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

from prompts import build_messages
from run_eval import load_items

NEAR_DUPLICATE = 0.7  # word-set Jaccard at or above this counts as the same question


def words(text):
    return frozenset(re.findall(r"[a-z0-9_]+", text.lower()))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def too_close(question_words, eval_words):
    return any(jaccard(question_words, w) >= NEAR_DUPLICATE for w in eval_words)


def normalized_sql(sql):
    return re.sub(r"\s+", " ", sql.strip().rstrip(";").lower())


def filter_rows(rows, eval_words, eval_exact):
    """Drop rows equal or near-equal to an eval question, and repeats within the training rows: the same
    words on the same database (any source), or a synthetic row whose SQL is already there. Spider rows are
    never dropped for sharing SQL, since their paraphrases are human-written training signal."""
    kept, removed, seen = [], {"exact_eval": 0, "near_eval": 0, "repeat_in_train": 0}, set()
    for row in rows:
        q = row["question"].strip().lower()
        w = words(q)
        sql = normalized_sql(row["gold_sql"])
        if q in eval_exact:
            removed["exact_eval"] += 1
        elif too_close(w, eval_words):
            removed["near_eval"] += 1
        elif (row["db_path"], w) in seen or (row["source"] == "synthetic" and (row["db_path"], sql) in seen):
            removed["repeat_in_train"] += 1
        else:
            seen.add((row["db_path"], sql))
            seen.add((row["db_path"], w))
            kept.append(row)
    return kept, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider-train", required=True)
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--dev-json", required=True, help="Spider dev.json: every dev question, usable or not")
    ap.add_argument("--fresh", nargs="+", required=True, help="items.jsonl of fresh sets (several seeds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    eval_questions = [e["question"] for e in json.loads(Path(args.dev_json).read_text())]
    for path in args.fresh:
        eval_questions += [it["question"] for it in load_items(path)]
    eval_exact = {q.strip().lower() for q in eval_questions}
    eval_words = {words(q) for q in eval_questions}

    rows = []
    for source, path in (("spider_train", args.spider_train), ("synthetic", args.synthetic)):
        for it in load_items(path):
            rows.append({**it, "source": source})
    kept, removed = filter_rows(rows, eval_words, eval_exact)
    random.Random(args.seed).shuffle(kept)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as train, open(out / "provenance.jsonl", "w") as prov:
        for i, r in enumerate(kept):
            messages = build_messages(r["db_path"], r["question"]) + [
                {"role": "assistant", "content": f"```sql\n{r['gold_sql'].strip().rstrip(';')}\n```"}]
            train.write(json.dumps({"id": i, "messages": messages}) + "\n")
            prov.write(json.dumps({"id": i, "source": r["source"], "orig_id": r["id"], "generator": r.get("generator"),
                                   "verified_by": r.get("verified_by"), "db": os.path.basename(r["db_path"])}) + "\n")
    report = {"input": {s: sum(r["source"] == s for r in rows) for s in ("spider_train", "synthetic")},
              "removed": removed, "kept": {s: sum(r["source"] == s for r in kept) for s in ("spider_train", "synthetic")},
              "eval_questions_checked": len(eval_questions), "near_duplicate_jaccard": NEAR_DUPLICATE}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
