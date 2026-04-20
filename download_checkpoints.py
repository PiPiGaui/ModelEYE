"""
Download SAM3 checkpoints from HuggingFace.
Run AFTER: huggingface-cli login
"""

from huggingface_hub import hf_hub_download
import os

os.makedirs("checkpoints", exist_ok=True)

VARIANTS = {
    "large": "sam3_large.pt",
    "small": "sam3_small.pt",
}

for variant, filename in VARIANTS.items():
    print(f"Downloading {variant}...")
    path = hf_hub_download(
        repo_id="facebook/sam3",
        filename=filename,
        local_dir="checkpoints",
    )
    print(f"  → {path}")

print("\nDone. Update config/train.yaml → model.checkpoint accordingly.")
