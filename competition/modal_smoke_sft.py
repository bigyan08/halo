"""Phase 1 smoke test: 10 LoRA SFT steps of the shipped Qwen3-4B recipe on 1 H100.
Only checks the Modal + Halo plumbing and measures step time. Not a result.

  modal run competition/modal_smoke_sft.py
"""
from pathlib import Path

import modal

app = modal.App("halo-smoke-sft")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({
        "HALO_IN_CONTAINER": "1",
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
    })
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
OUT = Path("/mnt/halo/checkpoints/smoke-sft")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=1500)  # hard cap ~ $1.65
def smoke() -> int:
    import os

    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    cfg = wh.InlineConfig(
        model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        output_dir=OUT,
        dataset=("HuggingFaceH4/ultrachat_200k@train_sft[:2000]",),
        extra=(
            wh.ConfigEntry(key="conversation_field", value="messages"),
            wh.ConfigEntry(key="assistant_message_template", value="<|im_start|>assistant\n"),
            wh.ConfigEntry(key="use_peft", value=True),
            wh.ConfigEntry(key="lora_r", value=64),
            wh.ConfigEntry(key="lora_alpha", value=128),
            wh.ConfigEntry(key="per_device_train_batch_size", value=4),
            wh.ConfigEntry(key="gradient_accumulation_steps", value=4),
            wh.ConfigEntry(key="max_steps", value=10),
            wh.ConfigEntry(key="max_length", value=4096),
            wh.ConfigEntry(key="packing", value=True),
            wh.ConfigEntry(key="logging_steps", value=1),
            wh.ConfigEntry(key="save_strategy", value="no"),
            wh.ConfigEntry(key="report_to", value="none"),
        ),
    )
    result = wh.sft(cfg)
    log = OUT / "log" / "run.log"
    if log.exists():
        print("---- tail of run.log ----")
        print("\n".join(log.read_text().splitlines()[-40:]))
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    if rc != 0:
        raise SystemExit(rc)
