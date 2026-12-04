import modal

app = modal.App("halo-check")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper")
    .entrypoint([])  # in case the image starts its own process
)

@app.function(image=image, gpu="H100", timeout=600)
def check():
    import subprocess
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run(["halo", "--help"], check=True)