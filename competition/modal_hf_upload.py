"""Upload a merged model from the Volume to a Hugging Face model repo, from Modal (token from the `hf-token` secret).

  modal run competition/modal_hf_upload.py --src /mnt/halo/models/final-v2-merged --repo Bigyan08/qwen3-4b-sql-halo
The model card (competition/MODEL_CARD.md) is uploaded as README.md; --card-only uploads just the card.
"""
from pathlib import Path

import modal

app = modal.App("sqlrl-hf-upload")
image = modal.Image.debian_slim().pip_install("huggingface_hub")
if modal.is_local():
    image = image.add_local_file(Path(__file__).parent / "MODEL_CARD.md", "/MODEL_CARD.md")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("hf-token")], timeout=1800, cpu=2)
def upload(src: str, repo: str, card_only: bool) -> list[str]:
    from huggingface_hub import HfApi  # only exists in the image

    api = HfApi()  # reads HF_TOKEN from the secret
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not card_only:
        api.upload_folder(folder_path=src, repo_id=repo, repo_type="model", commit_message="Merged checkpoint",
                          ignore_patterns=["README.md"])
    api.upload_file(path_or_fileobj="/MODEL_CARD.md", path_in_repo="README.md", repo_id=repo, commit_message="Model card")
    info = api.model_info(repo)
    return [f"{s.rfilename}" for s in info.siblings] + [f"private={info.private}"]


@app.local_entrypoint()
def main(src: str = "/mnt/halo/models/final-v2-merged", repo: str = "Bigyan08/qwen3-4b-sql-halo", card_only: bool = False) -> None:
    print(upload.remote(src, repo, card_only))
