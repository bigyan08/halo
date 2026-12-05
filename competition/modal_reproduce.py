"""Run competition/reproduce.sh on Modal: the same public Halo image, local copies of the released data.
The rebuilt model is copied to the Volume as /mnt/halo/models/repro-final-merged so modal_eval.py can score it.

  modal run competition/modal_reproduce.py              # full run (about 2 hours on one H100)
  modal run competition/modal_reproduce.py --smoke      # 2 steps per stage: checks the chaining, not the numbers
"""
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("sqlrl-reproduce")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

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


@app.function(image=image, gpu="H100", timeout=10800, volumes={"/mnt/halo": volume})  # hard cap about 12 USD
def reproduce(smoke: bool) -> dict:
    env = {"DATA_DIR": "/data_in", "WORK": "/tmp/sqlrl_run", **({"MAX_STEPS": "2"} if smoke else {})}
    start = time.time()
    code = subprocess.run(["bash", "competition/reproduce.sh"], cwd="/workspace", env={**os.environ, **env}).returncode
    seconds = round(time.time() - start)
    if code == 0 and not smoke:
        shutil.copytree("/tmp/sqlrl_run/models/final-v2-merged", "/mnt/halo/models/repro-final-merged", dirs_exist_ok=True)
        volume.commit()
    return {"exit_code": code, "seconds": seconds}


@app.local_entrypoint()
def main(smoke: bool = False) -> None:
    result = reproduce.remote(smoke)
    print(result)
    raise SystemExit(result["exit_code"])
