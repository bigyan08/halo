"""Convert a Spider split (dev.json + database/ folder) into our items.jsonl format.
Keeps only items whose gold query runs and has a non-trivial answer.

  python prep_spider.py --spider-dir /path/to/spider --split dev --out data/spider_dev --limit 300
"""
import argparse
import json
import os
import random
from pathlib import Path

from reward import usable_gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider-dir", required=True)
    ap.add_argument("--split", default="dev")  # dev.json (use train_spider.json for train)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    spider = Path(args.spider_dir)
    split_file = spider / ("dev.json" if args.split == "dev" else f"{args.split}.json")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    items = []
    for n, ex in enumerate(json.loads(split_file.read_text())):
        db_file = spider / "database" / ex["db_id"] / f"{ex['db_id']}.sqlite"
        if not usable_gold(str(db_file), ex["query"]):
            continue
        items.append({"id": f"spider_{args.split}_{n}",
                      "db_path": os.path.relpath(db_file, out),
                      "question": ex["question"], "gold_sql": ex["query"]})

    if args.limit and len(items) > args.limit:
        items = random.Random(0).sample(items, args.limit)
    (out / "items.jsonl").write_text("\n".join(json.dumps(it) for it in items) + "\n")
    print(f"kept {len(items)} usable items, wrote {out / 'items.jsonl'}")


if __name__ == "__main__":
    main()
