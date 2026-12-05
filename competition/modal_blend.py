"""Weight interpolation between the base model and the final model: W(a) = base + a * (final - base).

  modal run competition/modal_blend.py --final /mnt/halo/models/final-v2-merged --alphas 0.9,0.8,0.7,0.5
Writes /mnt/halo/models/blend-a<alpha> on the Volume (full bf16 weights, tokenizer and config copied from the final model).
"""
import shutil
from pathlib import Path

import modal

app = modal.App("sqlrl-blend")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(
    {"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp"})
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
COPY = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "vocab.json", "merges.txt")


def load_all(folder):
    from safetensors.torch import load_file  # noqa: PLC0415 (only inside the container image)
    tensors = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return tensors


@app.function(image=image, cpu=4, memory=49152, volumes={"/mnt/halo": volume}, timeout=1800)
def blend(final: str, alphas: str) -> list[str]:
    import torch  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    base_dir = snapshot_download("Qwen/Qwen3-4B", allow_patterns=["*.safetensors", "*.json"])
    base, tuned = load_all(base_dir), load_all(final)
    assert base.keys() == tuned.keys(), (set(base) ^ set(tuned))
    outs = []
    for alpha in (float(a) for a in alphas.split(",")):
        mixed = {k: (base[k].float() + alpha * (tuned[k].float() - base[k].float())).to(tuned[k].dtype).contiguous()
                 for k in tuned}
        out = Path(f"/mnt/halo/models/blend-a{alpha}")
        out.mkdir(parents=True, exist_ok=True)
        save_file(mixed, str(out / "model.safetensors"), metadata={"format": "pt"})
        for name in COPY:
            if (Path(final) / name).exists():
                shutil.copy(Path(final) / name, out / name)
        outs.append(str(out))
        del mixed
    volume.commit()
    return outs


@app.local_entrypoint()
def main(final: str = "/mnt/halo/models/final-v2-merged", alphas: str = "0.9,0.8,0.7,0.5") -> None:
    print(blend.remote(final, alphas))
