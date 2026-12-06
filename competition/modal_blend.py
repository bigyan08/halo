"""Weight interpolation between the base model and a tuned model on Modal (the maths is in sqlrl/blend_weights.py).

  modal run competition/modal_blend.py --final /mnt/halo/models/final-v2-merged --alphas 0.9,0.8,0.7,0.5
Writes /mnt/halo/models/<prefix><alpha> on the Volume (default prefix blend-a). --base names the untuned model (default Qwen/Qwen3-4B).
--same-as FOLDER checks the result is tensor-for-tensor equal to an earlier blend.
"""
from pathlib import Path

import modal

app = modal.App("sqlrl-blend")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env(
    {"HF_HOME": "/mnt/halo/hf", "TMPDIR": "/mnt/halo/tmp", "PYTHONPATH": "/sqlrl"})
if modal.is_local():
    image = image.add_local_dir(Path(__file__).resolve().parent.parent / "sqlrl", "/sqlrl", ignore=["__pycache__"])
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, cpu=4, memory=49152, volumes={"/mnt/halo": volume}, timeout=1800)
def blend(final: str, alphas: str, prefix: str, same_as: str, base: str) -> list[str]:
    import torch  # noqa: PLC0415
    from blend_weights import blend as blend_weights, load_all  # noqa: PLC0415 (only inside the container image)
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    base_dir = snapshot_download(base, allow_patterns=["*.safetensors", "*.json"])
    outs = []
    for alpha in (float(a) for a in alphas.split(",")):
        out = f"/mnt/halo/models/{prefix}{alpha}"
        blend_weights(base_dir, final, alpha, out)
        outs.append(out)
        if same_as:  # the saved blend must match an earlier one tensor for tensor
            new, old = load_all(out), load_all(same_as)
            assert new.keys() == old.keys() and all(torch.equal(new[k], old[k]) for k in new), "blend differs"
    volume.commit()
    return outs


@app.local_entrypoint()
def main(final: str = "/mnt/halo/models/final-v2-merged", alphas: str = "0.9,0.8,0.7,0.5", prefix: str = "blend-a", same_as: str = "", base: str = "Qwen/Qwen3-4B") -> None:
    print(blend.remote(final, alphas, prefix, same_as, base))
