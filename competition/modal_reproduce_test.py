"""Smoke test of competition/reproduce.sh on Modal: the same public Halo image, 2 steps per stage, local copies of the data.
Checks that the stages chain (SFT, merge, GRPO, merge, rejection-sampling SFT, merge), not the numbers.

  modal run competition/modal_reproduce_test.py
"""
import os
import shutil
import subprocess
from pathlib import Path

import modal

app = modal.App("sqlrl-reproduce-test")

ROOT = Path(__file__).resolve().parent.parent if modal.is_local() else Path("/")
STAGING = ROOT.parent / "data" / "repro_staging"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp"})
)
if modal.is_local():
    DATA = ROOT.parent / "data" / "sqlrl"
    STAGING.mkdir(parents=True, exist_ok=True)
    for src, dst in (("sft/train.jsonl", "sft/train.jsonl"), ("grpo/r1_fuzzed/groups.jsonl", "grpo/r1_fuzzed/groups.jsonl"),
                     ("rft/train.jsonl", "rft/train.jsonl")):
        (STAGING / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / src, STAGING / dst)
    image = (image.add_local_dir(ROOT / "competition", "/workspace/competition", ignore=["__pycache__", "results"])
             .add_local_dir(STAGING, "/data_in"))


@app.function(image=image, gpu="H100", timeout=2400)  # hard cap about 2.6 USD
def smoke() -> int:
    env = {"DATA_DIR": "/data_in", "MAX_STEPS": "2", "WORK": "/tmp/sqlrl_run"}
    return subprocess.run(["bash", "competition/reproduce.sh"], cwd="/workspace", env={**os.environ, **env}).returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    raise SystemExit(rc)
