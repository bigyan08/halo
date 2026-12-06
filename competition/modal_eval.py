"""Score a model with vLLM on one H100: serve it, run sqlrl/run_eval.py on Spider dev and fresh items.
Same server image, flags and sampling for every model we compare.

  modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label base [--sets fresh_s1000]
  modal run competition/modal_eval.py --model Qwen/Qwen3-4B --label sft_v1 --lora /mnt/halo/checkpoints/sft-v1/checkpoint-200 --lora-rank 32
With --lora the base and the adapter are served by one server and both are scored (same hardware, flags, sampling).
--sets general runs sqlrl/general_check.py instead (IFEval, MMLU, GSM8K, tool use; no SQL prompt, results <label>_general_<alias>.json).
Results are written to ../data/sqlrl/results/<label>_<set>.json (label_base_<set>.json and label_sft_<set>.json with --lora)
"""
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("sqlrl-eval")

# The file is imported again inside the container, where these folders do not exist.
ROOT = Path(__file__).resolve().parent.parent if modal.is_local() else Path("/")
DATA = ROOT.parent / "data"
SQLRL = ROOT / "sqlrl"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    # the image has python3 only, and Modal looks for `python`
    .run_commands("ln -sf /usr/bin/python3 /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
                  # general_check.py: lm_eval only for its IFEval checker, so no dependencies pulled in
                  "python3 -m pip install --no-cache-dir --no-deps lm_eval==0.4.9.1",
                  "python3 -m pip install --no-cache-dir langdetect immutabledict nltk absl-py pandas pyarrow")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
)
if modal.is_local():
    image = (
        image.add_local_dir(SQLRL, "/sqlrl", ignore=["__pycache__"])
        .add_local_dir(DATA / "sqlrl" / "spider_dev", "/data/sqlrl/spider_dev")
        .add_local_dir(DATA / "sqlrl" / "fresh_s1000", "/data/sqlrl/fresh_s1000")
        .add_local_dir(DATA / "sqlrl" / "app", "/data/sqlrl/app")
        .add_local_dir(DATA / "sqlrl" / "met", "/data/sqlrl/met")
        .add_local_dir(DATA / "spider" / "spider_data" / "database", "/data/spider/spider_data/database")
    )
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
SETS = {"spider_dev": "/data/sqlrl/spider_dev/items.jsonl", "fresh_s1000": "/data/sqlrl/fresh_s1000/items.jsonl",
        "app": "/data/sqlrl/app/items.jsonl", "met": "/data/sqlrl/met/items.jsonl",
        # BIRD dev lives on the Volume (1.4 GB of databases, uploaded once): see sqlrl/prep_bird.py
        "bird_nohint": "/mnt/halo/data/bird/items_nohint.jsonl", "bird_hint": "/mnt/halo/data/bird/items_hint.jsonl"}


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=1800)  # hard cap ~ $2
def evaluate(model: str, no_think: bool = True, sets: str = "spider_dev,fresh_s1000", lora: str = "",
             lora_rank: int = 32, think_limit: int = 0, save_replies: bool = False, temperature: float = 0.6, note: str = "", general_n: str = "") -> dict:
    Path("/mnt/halo/hf").mkdir(parents=True, exist_ok=True)
    cmd = ["vllm", "serve", model, "--served-model-name", "m", "--max-model-len", "8192", "--seed", "0", "--port", "8000"]
    general = sets == "general"
    if general:  # tool calls need a parser; plain chat is unaffected
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    if lora:
        cmd += ["--enable-lora", "--max-lora-rank", str(lora_rank), "--lora-modules", f"sft={lora}"]
    server = subprocess.Popen(cmd)
    served = {"base": "m", **({"sft": "sft"} if lora else {})}
    try:
        for _ in range(300):  # wait up to 10 minutes for the model to load
            if server.poll() is not None:
                raise RuntimeError("vllm exited while loading")
            try:
                if urllib.request.urlopen("http://localhost:8000/health", timeout=2).status == 200:
                    break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("vllm did not become healthy")
        out = {}
        for alias, model_name in served.items():
            if general:
                res = f"/tmp/{alias}_general.json"
                cmd = ["python3", "/sqlrl/general_check.py", "--model", model_name, "--base-url",
                       "http://localhost:8000/v1", "--out", res]
                if general_n:  # "MMLU_N,GSM_N": a larger sample for a paired comparison
                    mmlu_n, gsm_n = general_n.split(",")
                    cmd += ["--mmlu-n", mmlu_n, "--gsm-n", gsm_n]
                done = subprocess.run(cmd, cwd="/sqlrl", capture_output=True, text=True)
                print(done.stdout, done.stderr[-3000:] if done.returncode else "")
                done.check_returncode()
                out[f"general_{alias}"] = json.loads(Path(res).read_text())
                continue
            for name in sets.split(","):
                res = f"/tmp/{alias}_{name}.json"
                cmd = ["python3", "/sqlrl/run_eval.py", "--items", SETS[name], "--model", model_name, "--base-url",
                       "http://localhost:8000/v1", "--workers", "64", "--out", res, "--temperature", str(temperature)]
                if no_think:
                    cmd.append("--no-think")
                if save_replies:
                    cmd.append("--save-replies")
                if note:
                    cmd += ["--note", note]
                # BIRD's databases are large: with 64 queries graded at once the 5 s limit would fail some gold queries
                env = {**os.environ, "SQLRL_SQL_TIMEOUT": "30"} if name.startswith("bird") else None
                done = subprocess.run(cmd, cwd="/sqlrl", capture_output=True, text=True, env=env)
                print(done.stdout, done.stderr[-3000:] if done.returncode else "")
                done.check_returncode()
                out[f"{alias}_{name}" if lora else name] = json.loads(Path(res).read_text())
            if think_limit:  # efficiency: thinking ON, first N Spider dev items, one seed, room to think
                res = f"/tmp/{alias}_think.json"
                cmd = ["python3", "/sqlrl/run_eval.py", "--items", SETS["spider_dev"], "--model", model_name,
                       "--base-url", "http://localhost:8000/v1", "--workers", "64", "--seeds", "0", "--limit",
                       str(think_limit), "--max-tokens", "6000", "--out", res]
                print(subprocess.run(cmd, cwd="/sqlrl", check=True, capture_output=True, text=True).stdout)
                out[f"{alias}_think_spider_dev"] = json.loads(Path(res).read_text())
        return out
    finally:
        server.terminate()


@app.local_entrypoint()
def main(model: str, label: str, no_think: bool = True, sets: str = "spider_dev,fresh_s1000", lora: str = "",
         lora_rank: int = 32, think_limit: int = 0, save_replies: bool = False, temperature: float = 0.6, note: str = "", general_n: str = "") -> None:
    out = evaluate.remote(model, no_think, sets, lora, lora_rank, think_limit, save_replies, temperature, note, general_n)
    res_dir = DATA / "sqlrl" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    for name, result in out.items():
        if name.startswith("general_"):
            (res_dir / f"{label}_{name}.json").write_text(json.dumps(result, indent=2))
            for r in result:
                print(f"{label} {name} {r['task']}: {r['score']:.3f} (n={r['n']}, tokens {r['avg_tokens']:.0f}, "
                      f"cut off {r['cut_off']}, sql blocks {r['sql_blocks']})")
            continue
        (res_dir / f"{label}_{name}.json").write_text(json.dumps(result, indent=2))
        print(f"{label} {name}: acc {result['accuracy_mean']:.3f} +/- {result['accuracy_std']:.3f}, "
              f"avg tokens {result['avg_tokens_mean']:.1f}, labels {result['runs'][-1]['labels']}")
