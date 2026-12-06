"""General-capability check against an OpenAI-compatible server: instruction following (IFEval, official checker),
knowledge (MMLU sample), math (GSM8K sample) and tool use (BFCL "simple", simplified checker).
No SQL system prompt, temperature 0, one model per call. Needs lm_eval (installed --no-deps), langdetect,
immutabledict, nltk, openai, pandas.

  python general_check.py --model m --base-url http://localhost:8000/v1 --out general_m.json
"""
import argparse
import importlib.util
import json
import random
import re
import sys
import types
from concurrent.futures import ThreadPoolExecutor

import nltk
import pandas as pd
from huggingface_hub import hf_hub_download
from openai import OpenAI

MMLU_N, GSM_N, BFCL_N = 400, 250, 100


def load_ifeval_checker():
    """lm_eval's package __init__ pulls in its whole stack, so import only the ifeval folder."""
    loc = list(importlib.util.find_spec("lm_eval").submodule_search_locations)
    for name, path in (("lm_eval", loc), ("lm_eval.tasks", [loc[0] + "/tasks"])):
        module = types.ModuleType(name)
        module.__path__ = path
        sys.modules[name] = module
    nltk.download("punkt_tab", quiet=True)
    from lm_eval.tasks.ifeval import utils  # noqa: PLC0415 (needs the stub modules above)
    return utils.process_results


def ask(client, model, content, think, max_tokens, tools=None):
    """Returns (reply text without the think block, tool calls, completion tokens, was_cut_off)."""
    kwargs = dict(model=model, messages=[{"role": "user", "content": content}], temperature=0, seed=0,
                  max_tokens=max_tokens)
    if not think:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        kwargs["tools"] = tools
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            break
        except Exception as e:  # noqa: BLE001
            error = e
    else:
        raise RuntimeError(f"API failed 3 times: {error}")
    msg = resp.choices[0].message
    text = msg.content or ""
    cut = resp.choices[0].finish_reason == "length"
    if think:
        text = text.split("</think>")[-1].strip() if "</think>" in text else ""  # no </think> = never answered
    return text, msg.tool_calls or [], resp.usage.completion_tokens, cut


def run_all(fn, items, workers=64):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def summarize(name, scores, rows, extra=None):
    return {"task": name, "n": len(scores), "score": sum(scores) / len(scores),
            "avg_tokens": sum(r[2] for r in rows) / len(rows), "cut_off": sum(r[3] for r in rows),
            "sql_blocks": sum("```sql" in r[0].lower() for r in rows), "per_item": [int(bool(x)) for x in scores],
            **(extra or {})}


def ifeval(client, model, process_results):
    path = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
    docs = [json.loads(line) for line in open(path)]
    rows = run_all(lambda d: ask(client, model, d["prompt"], False, 1280), docs)
    res = [process_results(d, [r[0]]) for d, r in zip(docs, rows)]
    loose = sum(r["prompt_level_loose_acc"] for r in res) / len(res)
    return summarize("ifeval_think_off", [r["prompt_level_strict_acc"] for r in res], rows, {"loose": loose})


def mmlu(client, model):
    path = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(path).sample(MMLU_N, random_state=0)
    items = df.to_dict("records")

    def prompt(it):
        opts = "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", it["choices"]))
        return f"{it['question']}\n{opts}\nAnswer with the letter of the correct option only."

    rows = run_all(lambda it: ask(client, model, prompt(it), False, 32), items)
    scores = []
    for it, r in zip(items, rows):
        m = re.search(r"\b([ABCD])\b", r[0])
        scores.append(bool(m) and "ABCD".index(m.group(1)) == it["answer"])
    return summarize("mmlu_think_off", scores, rows, {"replies": [r[0] for r in rows], "gold": [int(it["answer"]) for it in items]})


def last_number(text):
    m = re.search(r"answer\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I) or None
    nums = [m.group(1)] if m else re.findall(r"-?[\d,]*\.?\d+", text)[-1:]
    return float(nums[0].replace(",", "")) if nums else None


def gsm8k(client, model, think):
    path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    items = pd.read_parquet(path).sample(GSM_N, random_state=0).to_dict("records")
    ask_text = "\n\nSolve it step by step, then finish with a line 'Answer: <number>'."
    rows = run_all(lambda it: ask(client, model, it["question"] + ask_text, think, 4096 if think else 1024), items)
    scores = []
    for it, r in zip(items, rows):
        got, gold = last_number(r[0]), float(it["answer"].split("####")[-1].replace(",", ""))
        scores.append(got is not None and abs(got - gold) < 1e-6)
    return summarize(f"gsm8k_think_{'on' if think else 'off'}", scores, rows)


def to_json_schema(node):
    """BFCL writes python type names; the tool API wants JSON-schema ones."""
    renamed = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    if isinstance(node, dict):
        return {k: (renamed.get(v, v) if k == "type" and isinstance(v, str) else to_json_schema(v))
                for k, v in node.items()}
    if isinstance(node, list):
        return [to_json_schema(v) for v in node]
    return node


def same_value(got, allowed):
    def norm(x):
        return x.strip().lower() if isinstance(x, str) else x
    return any(norm(got) == norm(a) or (isinstance(got, (int, float)) and isinstance(a, (int, float))
                                        and abs(got - a) < 1e-6) for a in allowed)


def bfcl(client, model):
    """Simplified check: right function name, every given argument allowed, every required one present."""
    qs = [json.loads(line) for line in open(hf_hub_download(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "BFCL_v3_simple.json", repo_type="dataset"))][:BFCL_N]
    gts = {r["id"]: r["ground_truth"][0] for r in map(json.loads, open(hf_hub_download(
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard", "possible_answer/BFCL_v3_simple.json",
        repo_type="dataset")))}

    def one(q):
        tools = [{"type": "function", "function": to_json_schema(f)} for f in q["function"]]
        return ask(client, model, q["question"][0][0]["content"], False, 512, tools)

    rows = run_all(one, qs)
    scores = []
    for q, r in zip(qs, rows):
        (name, allowed), = gts[q["id"]].items()
        ok = False
        if r[1]:
            call = r[1][0].function
            try:
                args = json.loads(call.arguments)
            except json.JSONDecodeError:
                args = None
            ok = (args is not None and call.name == name and all(k in allowed and same_value(v, allowed[k])
                                                                 for k, v in args.items())
                  and all(k in args or "" in v for k, v in allowed.items()))
        scores.append(ok)
    return summarize("bfcl_simple_think_off", scores, [(r[0], r[1], r[2], r[3]) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mmlu-n", type=int, default=MMLU_N, help="MMLU questions sampled (default: the earlier checks' size)")
    parser.add_argument("--gsm-n", type=int, default=GSM_N, help="GSM8K questions sampled (default: the earlier checks' size)")
    args = parser.parse_args()
    MMLU_N, GSM_N = args.mmlu_n, args.gsm_n
    random.seed(0)
    client = OpenAI(base_url=args.base_url, api_key="none")
    results = [ifeval(client, args.model, load_ifeval_checker()), mmlu(client, args.model),
               gsm8k(client, args.model, False), gsm8k(client, args.model, True), bfcl(client, args.model)]
    for r in results:
        print(r)
    json.dump(results, open(args.out, "w"), indent=2)
