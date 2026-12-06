"""Score a model on a SQL eval set. One command, several seeds.

Sanity checks (no model needed, should give 100% and 0%):
  python run_eval.py --items data/fresh_s1000/items.jsonl --model __gold__
  python run_eval.py --items data/fresh_s1000/items.jsonl --model __bad__

Real model behind any OpenAI-compatible server (OpenRouter, vLLM, SGLang):
  python run_eval.py --items data/spider_dev/items.jsonl --model qwen/qwen3-4b \
      --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY
"""
import argparse
import json
import os
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prompts import build_messages
from reward import CORRECT, grade


def load_items(path):
    path = Path(path)
    items = []
    for line in path.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            item["db_path"] = str((path.parent / item["db_path"]).resolve())
            items.append(item)
    return items


def get_reply(args, client, item, seed):
    """Returns (reply_text, completion_tokens)."""
    if args.model == "__gold__":  # sanity check: pretend to be a perfect model
        return item["gold_sql"], 0
    if args.model == "__bad__":  # sanity check: pretend to be a useless model
        return "SELECT 1", 0
    kwargs = dict(
        model=args.model,
        messages=build_messages(item["db_path"], item["question"], args.note),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=seed,
    )
    if args.no_think:  # same setting must be used for base and trained model
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            tokens = resp.usage.completion_tokens if resp.usage else 0
            return resp.choices[0].message.content or "", tokens
        except Exception as e:
            last_error = e
            time.sleep(2 * (attempt + 1))
    # fail loud: a silent empty reply would count as a wrong answer and make reruns disagree
    raise RuntimeError(f"API failed 3 times on {item['id']} (seed {seed}): {last_error}")


def run_seed(args, client, items, seed):
    def work(item):
        reply, tokens = get_reply(args, client, item, seed)
        return grade(item["db_path"], reply, item["gold_sql"]), tokens, reply

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(work, items))

    labels = [r[0] for r in results]
    failures = [
        {"id": it["id"], "question": it["question"], "label": lab, "reply": rep}
        for it, (lab, _, rep) in zip(items, results)
        if lab != CORRECT
    ]
    per_item = [[it["id"], lab, tok, rep.count("```") // 2] for it, (lab, tok, rep) in zip(items, results)]
    return {
        "seed": seed,
        "per_item": per_item,  # [id, label, completion tokens, number of fenced blocks]
        **({"replies": [[it["id"], rep] for it, (_, _, rep) in zip(items, results)]} if args.save_replies else {}),
        "accuracy": labels.count(CORRECT) / len(items),
        "avg_tokens": statistics.mean(r[1] for r in results),
        "labels": dict(Counter(labels)),
        "failures": failures[:50],  # keep some for failure analysis in the writeup
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (0 = all)")
    ap.add_argument("--save-replies", action="store_true", help="keep every reply in the result file (large)")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--note", default="", help="text appended to the user message (a prompt-change test; the submitted eval uses none)")
    ap.add_argument("--out", default="eval_result.json")
    args = ap.parse_args()

    items = load_items(args.items)
    if args.limit:
        items = items[: args.limit]
    client = None
    if not args.model.startswith("__"):
        from openai import OpenAI  # pip install openai (only needed for real models)

        client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "none"))

    runs = [run_seed(args, client, items, s) for s in args.seeds]
    accs = [r["accuracy"] for r in runs]
    summary = {
        "model": args.model,
        "items": args.items,
        "n_items": len(items),
        "accuracy_mean": statistics.mean(accs),
        "accuracy_std": statistics.pstdev(accs),
        "avg_tokens_mean": statistics.mean(r["avg_tokens"] for r in runs),
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"{args.model} on {len(items)} items, seeds {args.seeds}")
    print(f"  accuracy : {summary['accuracy_mean']:.3f} +/- {summary['accuracy_std']:.3f}")
    print(f"  avg completion tokens: {summary['avg_tokens_mean']:.1f}")
    print(f"  labels (last seed): {runs[-1]['labels']}")
    print(f"  saved to {args.out}")


if __name__ == "__main__":
    main()
