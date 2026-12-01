import os
import torch
from datapreprocessor.config import CHECKPOINT_PATH
from huggingface_hub import HfApi, create_repo


def main():
    checkpoint_path = os.environ.get("HF_CHECKPOINT", CHECKPOINT_PATH)
    repo_id = os.environ.get("HF_REPO_ID")
    token = os.environ.get("HF_TOKEN")

    if not repo_id or not token:
        raise ValueError("Set HF_REPO_ID and HF_TOKEN before exporting.")

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    output_dir = "hf_export"
    os.makedirs(output_dir, exist_ok=True)
    torch.save(state, os.path.join(output_dir, "preprocessor.pth"))

    create_repo(repo_id, token=token, repo_type="model", private=True, exist_ok=True)
    HfApi(token=token).upload_folder(folder_path=output_dir, repo_id=repo_id, repo_type="model")


if __name__ == "__main__":
    main()