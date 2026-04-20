# ModelEYE — 基于 SAM3 的分割模型训练框架

基于 Meta [SAM3 (Segment Anything Model 3)](https://github.com/facebookresearch/sam3) 构建的自定义分割模型训练框架，支持多卡服务器训练和本地单卡训练。

## 硬件支持

| 环境 | 配置 | 训练方式 |
|------|------|----------|
| 服务器 | 4×RTX 4090 (24GB) | 4卡 DDP 并行，全量微调，bf16 |
| 本地 | RTX 5060 Laptop (8GB) | 单卡，冻结 encoder，梯度累积，gradient checkpointing |
| 本地推理 | Intel NPU (AI Boost) | OpenVINO 加速推理 |

## 项目结构

```
ModelEYE/
├── install.sh                 # 服务器环境安装 (Ubuntu)
├── install.bat                # 本地环境安装 (Windows)
├── download_checkpoints.py    # 下载 SAM3 预训练权重
├── train.py                   # 训练脚本 (自动识别单卡/多卡)
├── losses.py                  # 损失函数 (Dice + BCE + IoU)
├── evaluate.py                # 评估脚本 (mIoU / mDice)
├── predict.py                 # GPU 推理
├── predict_npu.py             # Intel NPU 推理
├── export_openvino.py         # 导出 OpenVINO 格式
├── config/
│   ├── train.yaml             # 服务器训练配置
│   └── train_local.yaml       # 本地训练配置
└── dataset/
    └── custom_dataset.py      # 数据集加载 (COCO / 自定义格式)
```

## 快速开始

### 1. 环境安装

**服务器 (Ubuntu)：**
```bash
bash install.sh
```

**本地 (Windows)：**
```bat
install.bat
```

依赖：Python 3.12+、PyTorch 2.10+、CUDA 12.6+

### 2. 下载模型权重

需要先申请 [HuggingFace 访问权限](https://huggingface.co/facebook/sam3)：

```bash
huggingface-cli login
python download_checkpoints.py
```

### 3. 准备数据

支持两种数据格式：

**COCO 格式（推荐）：**
```
data/
├── train/
│   ├── images/          # *.jpg / *.png
│   └── annotations.json # COCO 标注
└── val/
    ├── images/
    └── annotations.json
```

**自定义格式：**
```
data/
├── train/
│   ├── images/    # *.jpg
│   └── masks/     # *.png (像素值 = 类别 ID)
└── val/
    ├── images/
    └── masks/
```

使用自定义格式时，将 `config/*.yaml` 中的 `format` 改为 `custom`。

### 4. 修改配置

编辑 `config/train.yaml`（服务器）或 `config/train_local.yaml`（本地）：

```yaml
data:
  categories:
    - "background"
    - "你的类别1"
    - "你的类别2"
```

### 5. 训练

**服务器 4 卡训练：**
```bash
torchrun --nproc_per_node=4 train.py --config config/train.yaml
```

**本地单卡训练：**
```bash
python train.py --config config/train_local.yaml
```

**断点续训：**
```bash
python train.py --config config/train.yaml --resume outputs/checkpoints/epoch_010_iou0.7500.pt
```

### 6. 评估

```bash
python evaluate.py --config config/train.yaml --checkpoint outputs/checkpoints/best.pt
```

输出 mIoU 和 mDice 指标。

### 7. 推理

**GPU 推理：**
```bash
python predict.py --image test.jpg --prompt "目标名称" --checkpoint outputs/checkpoints/best.pt
```

**NPU 推理（本地 Intel 笔记本）：**
```bash
# 先导出 OpenVINO 格式
python export_openvino.py --checkpoint outputs/checkpoints/best.pt

# 用 NPU 跑推理
python predict_npu.py --image test.jpg --prompt "目标名称" --checkpoint outputs/checkpoints/best.pt
```

## 训练配置说明

| 参数 | 服务器默认值 | 本地默认值 | 说明 |
|------|-------------|-----------|------|
| `batch_size` | 4 (×4卡=16) | 1 | 每张 GPU 的 batch 大小 |
| `image_size` | 1024 | 512 | 输入图片尺寸 |
| `precision` | bf16 | fp16 | 混合精度类型 |
| `freeze_image_encoder` | false | true | 冻结视觉编码器 |
| `gradient_checkpointing` | false | true | 梯度检查点（省显存） |
| `accumulation_steps` | 1 | 4 | 梯度累积步数 |
| `learning_rate` | 1e-4 | 5e-5 | 学习率 |

## 显存估算

| 配置 | 显存占用 |
|------|----------|
| 全量微调 + 1024px + batch=4 | ~20GB |
| 冻结 encoder + 512px + batch=1 | ~5GB |
| 冻结 encoder + 512px + batch=1 + grad ckpt | ~3.5GB |

## TensorBoard 监控

```bash
tensorboard --logdir outputs/logs
```

## 许可证

本项目基于 SAM3 构建，使用需遵守 [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE)。
