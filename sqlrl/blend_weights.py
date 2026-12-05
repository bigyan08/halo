"""Weight interpolation between the base model and a tuned model: W(a) = base + a * (tuned - base).

  python sqlrl/blend_weights.py --base DIR --tuned DIR --alpha 0.8 --out DIR
Writes one bf16 model.safetensors, and copies the tuned model's config and tokenizer files next to it.
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

COPY = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "vocab.json", "merges.txt")


def load_all(folder):
    tensors = {}
    for shard in sorted(Path(folder).glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    return tensors


def blend(base_dir, tuned_dir, alpha, out_dir):
    base, tuned = load_all(base_dir), load_all(tuned_dir)
    assert base.keys() == tuned.keys(), set(base) ^ set(tuned)
    mixed = {k: (base[k].float() + alpha * (tuned[k].float() - base[k].float())).to(tuned[k].dtype).contiguous()
             for k in tuned}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(mixed, str(out / "model.safetensors"), metadata={"format": "pt"})
    for name in COPY:
        if (Path(tuned_dir) / name).exists():
            shutil.copy(Path(tuned_dir) / name, out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tuned", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    blend(args.base, args.tuned, args.alpha, args.out)
