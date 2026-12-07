"""Steps before offline GRPO: merge the SFT adapter into the base model, then sample and score answer groups.

  modal run competition/modal_grpo_data.py::merge --adapter /mnt/halo/checkpoints/sft-v1/checkpoint-200 --out /mnt/halo/models/sft-v1-merged
  modal run competition/modal_grpo_data.py::sample --name debug --model /mnt/halo/models/sft-v1-merged [--n 8]
Prompts come from data/sqlrl/grpo/<name>/items.jsonl (sqlrl/build_grpo_prompts.py); groups land on the Volume at
/mnt/halo/data/grpo/<name>/groups.jsonl (+ groups_meta.jsonl).
"""
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("sqlrl-grpo-data")

ROOT = Path(__file__).resolve().parent.parent if modal.is_local() else Path("/")
DATA = ROOT.parent / "data"

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
)
vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf /usr/bin/python3 /usr/local/bin/python",
                  f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
)
if modal.is_local():
    vllm_image = (
        vllm_image.add_local_dir(ROOT / "sqlrl", "/sqlrl", ignore=["__pycache__"])
        .add_local_dir(DATA / "sqlrl" / "grpo", "/data/sqlrl/grpo")
        .add_local_dir(DATA / "spider" / "spider_data" / "database", "/data/spider/spider_data/database")
    )
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=halo_image, cpu=4, memory=32768, volumes={"/mnt/halo": volume}, timeout=1200)
def merge(adapter: str, out: str) -> int:
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    cmd = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir", out]
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3000)  # hard cap about 3.3 USD
def sample(name: str, model: str, n: int = 8) -> str:
    server = subprocess.Popen(["vllm", "serve", model, "--served-model-name", "m", "--max-model-len", "8192",
                               "--seed", "0", "--port", "8000"])
    try:
        for _ in range(300):
            if server.poll() is not None:
                raise RuntimeError("vllm exited while loading")
            try:
                if urllib.request.urlopen("http://localhost:8000/health", timeout=2).status == 200:
                    break
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError("vllm did not become healthy")
        out_dir = Path(f"/mnt/halo/data/grpo/{name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            ["python3", "/sqlrl/sample_groups.py", "--items", f"/data/sqlrl/grpo/{name}/items.jsonl", "--model", "m",
             "--base-url", "http://localhost:8000/v1", "--n", str(n), "--out", str(out_dir / "groups.jsonl")],
            cwd="/sqlrl", capture_output=True, text=True, env={**os.environ, "SQLRL_SQL_TIMEOUT": "30"})
        print(done.stdout, done.stderr[-3000:] if done.returncode else "")
        done.check_returncode()
        volume.commit()
        return done.stdout
    finally:
        server.terminate()


@app.local_entrypoint()
def main() -> None:
    raise SystemExit("run one of the steps: modal run competition/modal_grpo_data.py::merge | ::sample")
