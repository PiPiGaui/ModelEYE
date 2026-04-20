#!/bin/bash
# SAM3 fine-tuning environment setup
# Requirements: NVIDIA driver 525+ (supports CUDA 12.x), Ubuntu

set -e

echo "=== Creating conda environment ==="
conda create -n sam3 python=3.12 -y
conda activate sam3

echo "=== Installing PyTorch 2.10 + CUDA 12.8 ==="
# PyTorch bundles its own CUDA runtime, driver >= 525 is enough
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128

echo "=== Cloning SAM3 ==="
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e ".[train,dev]"
cd ..

echo "=== Installing extra dependencies ==="
pip install \
    albumentations>=1.4.0 \
    pycocotools \
    tensorboard \
    tqdm \
    matplotlib \
    einops \
    ninja

echo "=== Installing flash-attn (optional, speeds up training) ==="
pip install flash-attn-3 || echo "flash-attn install failed, skipping (not required)"

echo ""
echo "=== DONE ==="
echo "Next steps:"
echo "  1. Request HuggingFace access: https://huggingface.co/facebook/sam3"
echo "  2. Run: huggingface-cli login"
echo "  3. Run: python download_checkpoints.py"
echo "  4. Run: torchrun --nproc_per_node=4 train.py --config config/train.yaml"
