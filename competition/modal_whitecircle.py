"""Run a White Circle tool from the Halo image on a Modal CPU container (the host has no Halo environment).
The API key comes from the Modal secret `whitecircle` (variable WHITECIRCLE_API_KEY), never from a file in this repo.

  modal run competition/modal_whitecircle.py --args "python scripts/before_training/create_whitecircle_policies.py --environment-id ID --policies competition/whitecircle_policies.json --region us --dry-run"
"""
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("sqlrl-whitecircle")
ROOT = Path(__file__).resolve().parent.parent if modal.is_local() else Path("/")

image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .env({"PYTHONPATH": "/workspace", "HF_HOME": "/tmp/hf"}))
if modal.is_local():
    image = image.add_local_dir(ROOT / "competition", "/workspace/competition", ignore=["__pycache__", "results"])


@app.function(image=image, secrets=[modal.Secret.from_name("whitecircle")], cpu=2, timeout=3600)
def run(args: str) -> int:
    return subprocess.run(["bash", "-c", args], cwd="/workspace", env=os.environ).returncode


@app.local_entrypoint()
def main(args: str) -> None:
    raise SystemExit(run.remote(args))
