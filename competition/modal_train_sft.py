"""Run the SFT recipe on 1 H100 with Halo from the public image.

  modal run competition/modal_train_sft.py [--config sft_qwen3_4b_sql_spider_only.yaml]
  Data must be on the Volume first: modal volume put halo-runs <path>/train.jsonl /data/sft/train.jsonl
--method grpo/offline launches offline GRPO with a grpo_*.yaml config.
Extra Halo overrides can be passed as --overrides "--max_steps=10 --output_dir=/mnt/halo/checkpoints/x".
"""
import subprocess
from pathlib import Path

import modal

app = modal.App("halo-sft-sql")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
    })
)
if modal.is_local():  # this file is imported again in the container, where the repo is not
    image = image.add_local_dir(Path(__file__).parent / "configs", "/cfg")

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=7200)  # hard cap about 8 USD (the 941-step GRPO schedule takes about 98 min)
def train(config: str, overrides: str = "", method: str = "sft") -> int:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    cmd = ["halo", "launch", method, f"/cfg/{config}", "-n", "1", *overrides.split()]
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    volume.commit()
    return rc


@app.local_entrypoint()
def main(config: str = "sft_qwen3_4b_sql.yaml", overrides: str = "", method: str = "sft") -> None:
    rc = train.remote(config, overrides, method)
    if rc != 0:
        raise SystemExit(rc)
