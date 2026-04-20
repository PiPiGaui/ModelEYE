import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(image_size: int, is_train: bool):
    if is_train:
        return A.Compose([
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(image_size, image_size, border_mode=0, value=0, mask_value=0),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format="coco", label_fields=["category_ids"]))
    else:
        return A.Compose([
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(image_size, image_size, border_mode=0, value=0, mask_value=0),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(format="coco", label_fields=["category_ids"]))


class COCOSegDataset(Dataset):
    """
    COCO-format segmentation dataset for SAM3 fine-tuning.

    Expected structure:
        data/
          train/
            images/  (*.jpg / *.png)
            annotations.json  (COCO format)
          val/
            images/
            annotations.json
    """

    def __init__(self, image_dir: str, ann_file: str, categories: list[str],
                 image_size: int = 1024, is_train: bool = True):
        self.image_dir = image_dir
        self.categories = categories
        self.image_size = image_size
        self.transforms = build_transforms(image_size, is_train)

        with open(ann_file) as f:
            coco = json.load(f)

        self.images = {img["id"]: img for img in coco["images"]}
        self.cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}

        # group annotations by image
        self.ann_by_image: dict[int, list] = {}
        for ann in coco["annotations"]:
            self.ann_by_image.setdefault(ann["image_id"], []).append(ann)

        self.image_ids = [
            img_id for img_id in self.images
            if img_id in self.ann_by_image
        ]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]
        img_path = os.path.join(self.image_dir, img_info["file_name"])

        image = np.array(Image.open(img_path).convert("RGB"))
        h, w = image.shape[:2]

        anns = self.ann_by_image[img_id]
        masks, bboxes, cat_ids, text_prompts = [], [], [], []

        for ann in anns:
            seg = ann.get("segmentation")
            if not seg:
                continue
            mask = self._decode_mask(seg, h, w)
            masks.append(mask)
            bboxes.append(ann["bbox"])  # [x, y, w, h] COCO format
            cat_ids.append(ann["category_id"])
            text_prompts.append(self.cat_id_to_name.get(ann["category_id"], "object"))

        if not masks:
            # return a blank sample — collate_fn will skip it
            return None

        transformed = self.transforms(
            image=image,
            masks=masks,
            bboxes=bboxes,
            category_ids=cat_ids,
        )

        image_tensor = transformed["image"]  # (3, H, W)
        mask_tensors = torch.stack([
            torch.from_numpy(m).float() for m in transformed["masks"]
        ])  # (N, H, W)

        boxes = transformed["bboxes"]  # list of (x, y, w, h) after transform
        # convert to xyxy
        boxes_xyxy = []
        for x, y, bw, bh in boxes:
            boxes_xyxy.append([x, y, x + bw, y + bh])
        boxes_tensor = torch.tensor(boxes_xyxy, dtype=torch.float32)

        return {
            "image": image_tensor,
            "masks": mask_tensors,
            "boxes": boxes_tensor,
            "text_prompts": text_prompts,
            "image_id": img_id,
        }

    def _decode_mask(self, segmentation, h: int, w: int) -> np.ndarray:
        from pycocotools import mask as mask_util
        if isinstance(segmentation, dict):
            return mask_util.decode(segmentation).astype(np.uint8)
        # polygon
        rle = mask_util.frPyObjects(segmentation, h, w)
        rle = mask_util.merge(rle)
        return mask_util.decode(rle).astype(np.uint8)


class CustomMaskDataset(Dataset):
    """
    简单文件夹格式，不用 COCO JSON:
        data/
          images/  *.jpg
          masks/   *.png  (同名, 像素值=类别ID)
    """

    def __init__(self, image_dir: str, mask_dir: str, categories: list[str],
                 image_size: int = 1024, is_train: bool = True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.categories = categories
        self.transforms = build_transforms(image_size, is_train)

        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        self.samples = sorted([
            f for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in exts
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        fname = self.samples[idx]
        stem = os.path.splitext(fname)[0]

        image = np.array(Image.open(os.path.join(self.image_dir, fname)).convert("RGB"))
        mask_path = os.path.join(self.mask_dir, stem + ".png")
        mask = np.array(Image.open(mask_path))

        # 每个类别生成一个 binary mask
        masks, bboxes, cat_ids, text_prompts = [], [], [], []
        for cat_id, cat_name in enumerate(self.categories):
            if cat_id == 0:
                continue  # skip background
            m = (mask == cat_id).astype(np.uint8)
            if m.sum() == 0:
                continue
            ys, xs = np.where(m)
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
            masks.append(m)
            bboxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            cat_ids.append(cat_id)
            text_prompts.append(cat_name)

        if not masks:
            return None

        transformed = self.transforms(
            image=image, masks=masks, bboxes=bboxes, category_ids=cat_ids
        )
        image_tensor = transformed["image"]
        mask_tensors = torch.stack([
            torch.from_numpy(m).float() for m in transformed["masks"]
        ])
        boxes_xyxy = [
            [x, y, x + bw, y + bh] for x, y, bw, bh in transformed["bboxes"]
        ]
        boxes_tensor = torch.tensor(boxes_xyxy, dtype=torch.float32)

        return {
            "image": image_tensor,
            "masks": mask_tensors,
            "boxes": boxes_tensor,
            "text_prompts": text_prompts,
            "image_id": idx,
        }


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return batch  # list of dicts (variable num of masks per image)
