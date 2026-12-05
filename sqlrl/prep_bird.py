"""Convert BIRD dev (official dev.zip, dev_20240627) into our items format, with and without BIRD's evidence hint.

  python sqlrl/prep_bird.py --bird-dir DIR_WITH_dev.json_AND_dbs --out OUT_DIR
DIR must hold dev.json and dbs/dev_databases/<db>/<db>.sqlite. Writes OUT_DIR/items_nohint.jsonl (the headline set: our
model was trained without hints) and OUT_DIR/items_hint.jsonl (question plus the hint, a labelled secondary set).
db_path is relative to OUT_DIR/, so put dev_databases/ there too. Items whose gold query fails, times out or returns
nothing, 0 or NULL are dropped, as for Spider.
"""
import argparse
import json
from pathlib import Path

from reward import usable_gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.bird_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nohint, hint = [], []
    for ex in json.loads((root / "dev.json").read_text()):
        db = ex["db_id"]
        if not usable_gold(str(root / "dbs" / "dev_databases" / db / f"{db}.sqlite"), ex["SQL"]):
            continue
        base = {"id": f"bird_dev_{ex['question_id']}", "db_path": f"dev_databases/{db}/{db}.sqlite", "gold_sql": ex["SQL"]}
        nohint.append({**base, "question": ex["question"]})
        evidence = ex["evidence"].strip()
        hint.append({**base, "question": f"{ex['question']}\nHint: {evidence}" if evidence else ex["question"]})
    for name, items in (("items_nohint.jsonl", nohint), ("items_hint.jsonl", hint)):
        (out / name).write_text("".join(json.dumps(it) + "\n" for it in items))
    print(f"kept {len(nohint)} of 1534 questions")


if __name__ == "__main__":
    main()
