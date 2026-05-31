import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="briaai/RMBG-2.0",
    local_dir="./models/RMBG-2.0",
    token=os.environ.get("HF_TOKEN"),
)
