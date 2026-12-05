"""Pack Spider dev items and only the databases they use into one folder, for upload as the eval dataset.

  python sqlrl/make_eval_bundle.py --items ITEMS.jsonl --out DIR
Writes DIR/items.jsonl (db_path relative to DIR) and DIR/databases/<db>/<db>.sqlite.
"""
import argparse
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--items", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

items_path, out = Path(args.items), Path(args.out)
rows = [json.loads(line) for line in items_path.read_text().splitlines() if line.strip()]
for row in rows:
    src = (items_path.parent / row["db_path"]).resolve()
    dst = out / "databases" / src.parent.name / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copy(src, dst)
    row["db_path"] = str(dst.relative_to(out))
(out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} items, {len({r['db_path'] for r in rows})} databases -> {out}")
