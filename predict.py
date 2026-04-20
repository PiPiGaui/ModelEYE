"""
Single-image inference with a fine-tuned SAM3 model.
Usage:
    python predict.py --image path/to/image.jpg --prompt "your object" \
                      --checkpoint outputs/checkpoints/best.pt \
                      --config config/train.yaml
"""

import argparse
import yaml
import os
import torch
import numpy as np
import cv2
from PIL import Image


def predict(image_path: str, text_prompt: str, checkpoint_path: str, cfg: dict,
            threshold: float = 0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(variant=cfg["model"]["variant"])
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    processor = Sam3Processor(model)

    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    with torch.no_grad():
        state = processor.set_image(image)
        out = processor.set_text_prompt(state=state, prompt=text_prompt)

    masks = out["masks"]    # list of (H, W) tensors
    boxes = out["boxes"]    # list of [x1,y1,x2,y2]
    scores = out["scores"]  # list of float

    # pick best scoring mask
    best_idx = int(torch.stack(scores).argmax()) if scores else 0
    mask = (torch.sigmoid(masks[best_idx]) > threshold).cpu().numpy().astype(np.uint8)

    # overlay on original image
    img_np = np.array(image)
    colored = img_np.copy()
    colored[mask == 1] = (colored[mask == 1] * 0.5 + np.array([0, 120, 255]) * 0.5).astype(np.uint8)

    out_path = os.path.splitext(image_path)[0] + "_pred.png"
    cv2.imwrite(out_path, cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
    print(f"Saved prediction → {out_path}")
    print(f"Score: {scores[best_idx]:.4f}  |  Mask area: {mask.sum()} px")

    return mask, scores[best_idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="config/train.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    predict(args.image, args.prompt, args.checkpoint, cfg, args.threshold)
