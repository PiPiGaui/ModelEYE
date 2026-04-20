@echo off
REM Windows local setup — RTX 5060 Laptop
echo === Creating conda environment ===
conda create -n sam3 python=3.12 -y
call conda activate sam3

echo === Installing PyTorch + CUDA 12.8 ===
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128

echo === Cloning SAM3 ===
git clone https://github.com/facebookresearch/sam3.git
cd sam3
pip install -e ".[train,dev]"
cd ..

echo === Installing dependencies ===
pip install albumentations pycocotools tensorboard tqdm matplotlib einops pyyaml opencv-python onnx onnxruntime-openvino

echo.
echo === DONE ===
echo Next:
echo   1. huggingface-cli login
echo   2. python download_checkpoints.py
echo   3. python train.py --config config/train_local.yaml
pause
