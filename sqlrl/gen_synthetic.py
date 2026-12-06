"""Synthetic text-to-SQL rows: a generator model reads a Spider-train database and writes new question + SQL
pairs; a pair is kept only if the SQL runs, its answer is non-trivial, and at least --min-agree of the OTHER
models reach the same answer with the standard prompt. Every kept row records its generator and its verifiers.
Stops spending at --budget dollars.

  python gen_synthetic.py --items ../../data/sqlrl/train_spider/items.jsonl --dev ../../data/sqlrl/spider_dev/items.jsonl \
      --models MiniMaxAI/MiniMax-M3 deepseek-ai/DeepSeek-V4.1-Flash-1017 openai/gpt-oss-120b \
      --dbs 10 --per-db 5 --out ../../data/sqlrl/synth_trial
"""
import argparse
import json
import os
import random
import re
import sqlite3
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from pilot_generators import get_prices
from prompts import build_messages, schema_text
from reward import extract_sql, result_key, usable_gold
from run_eval import load_items

INSTRUCTIONS = """Write {n} new text-to-SQL training examples for the SQLite database below.
- Each example: a natural-language question a person would ask, and the SQLite query that answers it.
- Mix difficulty: about a quarter single-table, a third needing a JOIN, a quarter with GROUP BY / HAVING / aggregates, the rest nested queries, set operations (UNION / INTERSECT / EXCEPT) or sorting with LIMIT.
- Use only tables and columns that exist. Use values that really occur in the data (see the sample rows).
- Make each question unambiguous: say exactly what to return ("List only the names ...") and avoid top-k questions that could tie.
- Every query must return at least one row, and not just a constant.
- Reply with a JSON list only: [{{"question": "...", "sql": "..."}}, ...]

{schema}

Sample rows:
{samples}"""

JOIN_INSTRUCTIONS = """Write {n} new text-to-SQL training examples for the SQLite database below. Every example must need a JOIN of two or three tables.
- The column a query filters, sums, averages or counts must live in a different table from the column it returns or groups by (for example: a value of a parent table whose related rows in a child table pass a condition, or a total taken over the rows of a related table).
- Vary the shape: aggregates over a joined table, HAVING on a joined aggregate, a join through a link table, nested queries over a related table, EXCEPT or INTERSECT across related tables.
- Use only tables and columns that exist, and join on the real key columns. Use values that really occur in the data (see the sample rows).
- Make each question unambiguous: say exactly what to return ("List only the names ...") and avoid top-k questions that could tie.
- Every query must return at least one row, and not just a constant.
- Reply with a JSON list only: [{{"question": "...", "sql": "..."}}, ...]

{schema}

Sample rows:
{samples}"""


class Budget:
    """Dollars spent so far, and a count of calls that gave nothing usable, by model and reason."""

    def __init__(self, limit):
        self.limit, self.spent, self.lock = limit, 0.0, threading.Lock()
        self.failures = Counter()

    def fail(self, model, reason):
        with self.lock:
            self.failures[f"{model}: {reason}"] += 1

    def left(self):
        with self.lock:
            return self.spent < self.limit

    def add(self, usage, price):
        with self.lock:
            self.spent += usage.prompt_tokens * price[0] + usage.completion_tokens * price[1]


def sample_rows(db_path, per_table=3):
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    parts = []
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        rows = conn.execute(f'SELECT * FROM "{name}" LIMIT {per_table}').fetchall()
        parts.append(f"{name}: " + "; ".join(str(r) for r in rows))
    conn.close()
    return "\n".join(parts)


def ask(client, model, messages, price, budget, temperature, max_tokens):
    """One chat call; returns the reply text, or None when the budget is spent or the call fails."""
    if not budget.left():
        budget.fail(model, "budget spent")
        return None
    try:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    except Exception as e:
        budget.fail(model, f"api error {type(e).__name__}")
        return None
    budget.add(resp.usage, price)
    if not resp.choices[0].message.content:
        budget.fail(model, f"empty reply ({resp.choices[0].finish_reason})")
        return None
    return resp.choices[0].message.content


def parse_pairs(text):
    match = re.search(r"\[.*\]", text or "", flags=re.DOTALL)
    try:
        pairs = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        return []
    return [p for p in pairs if isinstance(p, dict) and isinstance(p.get("question"), str) and isinstance(p.get("sql"), str)]


def structure_counts(rows):
    patterns = {"join": r"\bjoin\b", "group_by": r"\bgroup by\b", "having": r"\bhaving\b", "order_limit": r"\border by\b.*\blimit\b",
                "nested": r"\(\s*select\b", "set_op": r"\b(union|intersect|except)\b", "distinct": r"\bdistinct\b"}
    return {k: sum(bool(re.search(p, r["gold_sql"], re.I | re.S)) for r in rows) for k, p in patterns.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, help="Spider-train items: the databases to write questions about")
    ap.add_argument("--dev", required=True, help="dev items: a new question equal to a dev question is dropped")
    ap.add_argument("--models", nargs="+", required=True, help="every model that may answer a question (verifiers)")
    ap.add_argument("--generators", nargs="+", default=None, help="models that write the rows; default: all of --models")
    ap.add_argument("--repeat", type=int, default=1, help="draws per generator and database")
    ap.add_argument("--dbs", type=int, default=10)
    ap.add_argument("--per-db", type=int, default=5)
    ap.add_argument("--min-agree", type=int, default=2, help="other models that must reach the same answer")
    ap.add_argument("--budget", type=float, default=1.5)
    ap.add_argument("--focus", choices=["mixed", "join"], default="mixed", help="join: every row needs a join across tables")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base-url", default="https://api.tokenfactory.nebius.com/v1/")
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev_questions = {it["question"].strip().lower() for it in load_items(args.dev)}
    dbs = sorted({it["db_path"] for it in load_items(args.items)})
    dbs = random.Random(args.seed).sample(dbs, args.dbs)

    api_key = os.environ[args.api_key_env]
    client = OpenAI(base_url=args.base_url, api_key=api_key)
    generators = args.generators or args.models
    prices = get_prices(args.base_url, api_key, args.models)
    budget = Budget(args.budget)

    def generate(job):
        generator, db_path = job
        prompt = (JOIN_INSTRUCTIONS if args.focus == "join" else INSTRUCTIONS).format(n=args.per_db, schema=schema_text(db_path), samples=sample_rows(db_path))
        text = ask(client, generator, [{"role": "user", "content": prompt}], prices[generator], budget, 0.8, 8000)
        pairs = parse_pairs(text)
        if text is not None and not pairs:
            budget.fail(generator, "reply had no parsable pairs")
        return [{"generator": generator, "db_path": db_path, **p} for p in pairs]

    with ThreadPoolExecutor(args.workers) as pool:
        candidates = [c for batch in pool.map(generate, [(m, d) for m in generators for d in dbs for _ in range(args.repeat)]) for c in batch]

    seen, valid = set(), []
    for c in candidates:
        question = c["question"].strip()
        if question.lower() in seen or question.lower() in dev_questions:
            continue
        sql = extract_sql(c["sql"])
        if usable_gold(c["db_path"], sql):
            seen.add(question.lower())
            valid.append({"generator": c["generator"], "db_path": c["db_path"], "question": question, "gold_sql": sql})

    def verify(row):
        gold_key = result_key(row["db_path"], row["gold_sql"])
        agreeing = []
        for model in args.models:
            if model == row["generator"]:
                continue
            reply = ask(client, model, build_messages(row["db_path"], row["question"]), prices[model], budget, 0.2, 2048)
            if reply is not None and result_key(row["db_path"], extract_sql(reply)) == gold_key:
                agreeing.append(model)
        return {**row, "verified_by": agreeing}

    with ThreadPoolExecutor(args.workers) as pool:
        verified = list(pool.map(verify, valid))
    kept = [r for r in verified if len(r["verified_by"]) >= args.min_agree]

    for i, r in enumerate(kept):
        r["id"] = f"synth_{i}"
        r["db_path"] = os.path.relpath(r["db_path"], out)
    (out / "items.jsonl").write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    (out / "candidates.jsonl").write_text("\n".join(json.dumps(r) for r in verified) + "\n")
    summary = {"candidates": len(candidates), "valid": len(valid), "kept": len(kept), "spent_usd": round(budget.spent, 4),
               "by_generator": {m: {"candidates": sum(c["generator"] == m for c in candidates),
                                    "valid": sum(v["generator"] == m for v in valid),
                                    "kept": sum(k["generator"] == m for k in kept)} for m in generators},
               "structure_of_kept": structure_counts(kept), "failed_calls": dict(budget.failures)}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
