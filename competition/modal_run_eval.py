"""Run competition/run_eval.sh as a judge would, in the public vLLM image on one H100, and time it.

  modal run competition/modal_run_eval.py [--model /mnt/halo/models/repro-final-merged] [--eval-repo Bigyan08/sqlrl-spider-dev-eval]
The repo files and the eval bundle are copied in; the model comes from the Volume (or the Hub).
"""
import os
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("sqlrl-run-eval-check")
ROOT = Path(__file__).resolve().parent.parent if modal.is_local() else Path("/")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands("ln -sf /usr/bin/python3 /usr/local/bin/python", f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")  # Modal needs python
)
if modal.is_local():
    image = (
        image.add_local_dir(ROOT / "sqlrl", "/repo/sqlrl", ignore=["__pycache__"])
        .add_local_file(ROOT / "competition" / "run_eval.sh", "/repo/competition/run_eval.sh")
        .add_local_dir(ROOT.parent / "data" / "eval_bundle", "/eval_bundle")
    )
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


# the secret is only needed while the repos are private
@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("hf-token")], timeout=1800)
def check(model: str, eval_repo: str) -> dict:
    start = time.time()
    env = {"MODEL": model, **({"EVAL_REPO": eval_repo} if eval_repo else {"EVAL_DIR": "/eval_bundle"}), "HF_TOKEN": os.environ["HF_TOKEN"], "OUT": "/tmp/sqlrl_eval", "HF_HOME": "/mnt/halo/hf", "PATH": "/usr/local/bin:/usr/bin:/bin"}
    done = subprocess.run(["bash", "competition/run_eval.sh"], cwd="/repo", env=env, capture_output=True, text=True)
    print(done.stdout[-1500:], done.stderr[-1500:])
    return {"exit_code": done.returncode, "seconds": round(time.time() - start)}


@app.local_entrypoint()
def main(model: str = "/mnt/halo/models/repro-final-merged", eval_repo: str = "") -> None:
    print(check.remote(model, eval_repo))
