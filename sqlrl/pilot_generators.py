"""Pilot: how well do candidate generator models answer Spider-train questions (gold is known)?
Same prompt as training and eval. Stops spending at --budget dollars (split evenly across models).

  python pilot_generators.py --items ../../data/sqlrl/train_spider/items.jsonl --dev ../../data/sqlrl/spider_dev/items.jsonl \
      --models deepseek-ai/DeepSeek-V4.1-Flash-1017 openai/gpt-oss-120b --out ../../data/sqlrl/pilot
"""
import argparse
import json
import os
import random
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from prompts import build_messages
from reward import CORRECT, grade
from run_eval import load_items

API_ERROR = "api_error"


def get_prices(base_url, api_key, models):
    """Dollars per token (input, output) from the provider's model list."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models?verbose=true", headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        listed = {m["id"]: m["pricing"] for m in json.load(resp)["data"]}
    return {m: (float(listed[m]["prompt"]), float(listed[m]["completion"])) for m in models}


def run_model(client, model, items, price, budget, max_tokens, workers):
    spent, lock = [0.0], threading.Lock()

    def work(item):
        with lock:
            if spent[0] >= budget:
                return None  # budget reached: skip, do not count as wrong
        try:
            resp = client.chat.completions.create(model=model, messages=build_messages(item["db_path"], item["question"]),
                                                  temperature=0.2, max_tokens=max_tokens)
        except Exception as e:
            return {"id": item["id"], "label": API_ERROR, "error": str(e)[:200], "tokens": 0}
        cost = resp.usage.prompt_tokens * price[0] + resp.usage.completion_tokens * price[1]
        with lock:
            spent[0] += cost
        reply = resp.choices[0].message.content or ""
        return {"id": item["id"], "label": grade(item["db_path"], reply, item["gold_sql"]), "reply": reply,
                "tokens": resp.usage.completion_tokens, "cost": cost}

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(work, items) if r is not None]
    graded = [r for r in rows if r["label"] != API_ERROR]
    return rows, {
        "model": model, "asked": len(rows), "api_errors": len(rows) - len(graded), "spent_usd": round(spent[0], 4),
        "accuracy": sum(r["label"] == CORRECT for r in graded) / max(len(graded), 1),
        "avg_completion_tokens": sum(r["tokens"] for r in graded) / max(len(graded), 1),
        "usd_per_1k_rows": round(1000 * spent[0] / max(len(graded), 1), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--dev", required=True, help="dev items: train questions equal to a dev question are skipped")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--budget", type=float, default=2.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base-url", default="https://api.tokenfactory.nebius.com/v1/")
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev_questions = {it["question"].strip().lower() for it in load_items(args.dev)}
    pool_items = [it for it in load_items(args.items) if it["question"].strip().lower() not in dev_questions]
    items = random.Random(0).sample(pool_items, args.n)

    api_key = os.environ[args.api_key_env]
    client = OpenAI(base_url=args.base_url, api_key=api_key)
    prices = get_prices(args.base_url, api_key, args.models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_model_budget = args.budget / len(args.models)
    for model in args.models:
        rows, summary = run_model(client, model, items, prices[model], per_model_budget, args.max_tokens, args.workers)
        (out / f"{model.replace('/', '__')}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
