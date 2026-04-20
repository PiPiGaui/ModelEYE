"""
Standalone evaluation script.
Usage:
    python evaluate.py --config config/train.yaml --checkpoint outputs/checkpoints/epoch_050_iou0.8500.pt
"""

import argparse
import yaml
import os
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset.custom_dataset import COCOSegDataset, CustomMaskDataset, collate_fn


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, eps: float = 1e-6):
    inter = (pred_mask & gt_mask).sum()
    union = (pred_mask | gt_mask).sum()
    iou = (inter + eps) / (union + eps)
    dice = (2 * inter + eps) / (pred_mask.sum() + gt_mask.sum() + eps)
    return float(iou), float(dice)


def evaluate(cfg: dict, checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(variant=cfg["model"]["variant"])
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device).eval()
    processor = Sam3Processor(model)

    fmt = cfg["data"]["format"]
    categories = cfg["data"]["categories"]
    image_size = cfg["data"]["image_size"]

    if fmt == "coco":
        dataset = COCOSegDataset(
            image_dir=os.path.join(cfg["data"]["val_dir"], "images"),
            ann_file=cfg["data"]["val_ann"],
            categories=categories,
            image_size=image_size,
            is_train=False,
        )
    else:
        dataset = CustomMaskDataset(
            image_dir=os.path.join(cfg["data"]["val_dir"], "images"),
            mask_dir=os.path.join(cfg["data"]["val_dir"], "masks"),
            categories=categories,
            image_size=image_size,
            is_train=False,
        )

    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=4, collate_fn=collate_fn)

    all_iou, all_dice = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            if batch is None:
                continue
            for sample in batch:
                image = sample["image"].unsqueeze(0).to(device)
                gt_masks = sample["masks"].numpy().astype(bool)
                boxes = sample["boxes"].to(device)
                text_prompts = sample["text_prompts"]

                state = processor.set_image(image)
                for i, prompt in enumerate(text_prompts):
                    out = processor.set_text_prompt(
                        state=state, prompt=prompt, box=boxes[i].unsqueeze(0)
                    )
                    pred = (torch.sigmoid(out["masks"][0]) > 0.5).cpu().numpy()
                    iou, dice = compute_metrics(pred, gt_masks[i])
                    all_iou.append(iou)
                    all_dice.append(dice)

    mean_iou = np.mean(all_iou)
    mean_dice = np.mean(all_dice)
    print(f"\n{'='*40}")
    print(f"mIoU  : {mean_iou:.4f}")
    print(f"mDice : {mean_dice:.4f}")
    print(f"Samples: {len(all_iou)}")
    print(f"{'='*40}")
    return mean_iou, mean_dice


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/train.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    evaluate(cfg, args.checkpoint)
