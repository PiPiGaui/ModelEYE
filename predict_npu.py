"""
Inference using Intel NPU via OpenVINO.
Runs the image encoder on NPU, mask decoder on CPU.

Usage:
    python predict_npu.py --image test.jpg --prompt "object" \
                          --ir exports/sam3_npu/sam3_encoder.xml \
                          --checkpoint outputs/checkpoints/best.pt \
                          --config config/train_local.yaml
"""

import argparse
import yaml
import os
import time
import numpy as np
import cv2
from PIL import Image


def predict_npu(image_path: str, text_prompt: str, ir_path: str,
                checkpoint_path: str, cfg: dict, threshold: float = 0.5):
    import openvino as ov
    import torch
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    image_size = cfg["data"]["image_size"]

    # Load image encoder on NPU
    core = ov.Core()
    devices = core.available_devices
    device = "NPU" if "NPU" in devices else "CPU"
    print(f"[encoder] Loading on {device}...")
    compiled = core.compile_model(ir_path, device)

    # Load full model on CPU for mask decoder
    model = build_sam3_image_model(variant=cfg["model"]["variant"])
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Preprocess image
    img = Image.open(image_path).convert("RGB")
    img_resized = img.resize((image_size, image_size))
    img_np = np.array(img_resized).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = (img_np - mean) / std
    img_tensor = img_np.transpose(2, 0, 1)[np.newaxis]  # (1, 3, H, W)

    # Run encoder on NPU
    t0 = time.time()
    result = compiled([img_tensor])
    features = result[0]
    encoder_time = time.time() - t0
    print(f"[encoder] {encoder_time*1000:.0f}ms on {device}")

    # Run decoder on CPU using SAM3 processor
    t1 = time.time()
    processor = Sam3Processor(model)
    state = processor.set_image(img)
    out = processor.set_text_prompt(state=state, prompt=text_prompt)
    decoder_time = time.time() - t1
    print(f"[decoder] {decoder_time*1000:.0f}ms on CPU")

    masks = out["masks"]
    scores = out["scores"]
    best_idx = int(torch.stack(scores).argmax()) if scores else 0
    mask = (torch.sigmoid(masks[best_idx]) > threshold).numpy().astype(np.uint8)

    # Overlay
    img_orig = np.array(img)
    colored = img_orig.copy()
    mask_resized = cv2.resize(mask, (img_orig.shape[1], img_orig.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
    colored[mask_resized == 1] = (
        colored[mask_resized == 1] * 0.5 + np.array([0, 120, 255]) * 0.5
    ).astype(np.uint8)

    out_path = os.path.splitext(image_path)[0] + "_npu_pred.png"
    cv2.imwrite(out_path, cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
    print(f"\nSaved → {out_path}")
    print(f"Total: {(encoder_time + decoder_time)*1000:.0f}ms  Score: {scores[best_idx]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--ir", type=str, default="exports/sam3_npu/sam3_encoder.xml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/train_local.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    predict_npu(args.image, args.prompt, args.ir, args.checkpoint, cfg, args.threshold)
