"""
SAM3 Fine-tuning — supports both local single-GPU and multi-GPU DDP.

Server (4x4090):
    torchrun --nproc_per_node=4 train.py --config config/train.yaml

Local (RTX 5060 8GB):
    python train.py --config config/train_local.yaml
"""

import os
import argparse
import yaml
import time
import math

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.custom_dataset import COCOSegDataset, CustomMaskDataset, collate_fn
from losses import SegmentationLoss


# ─── distributed helpers ────────────────────────────────────────────────────

def is_distributed():
    return dist.is_available() and dist.is_initialized()


def setup_distributed(backend: str = "nccl"):
    if "RANK" not in os.environ:
        return 0, 0, 1  # single GPU
    # Windows 不支持 nccl，自动切 gloo
    if os.name == "nt" and backend == "nccl":
        backend = "gloo"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_distributed():
    if is_distributed():
        dist.destroy_process_group()


def is_main_process():
    return not is_distributed() or dist.get_rank() == 0


# ─── model ──────────────────────────────────────────────────────────────────

def load_sam3_model(cfg: dict, device: torch.device):
    from sam3.model_builder import build_sam3_image_model
    ckpt_path = cfg["model"]["checkpoint"]
    model = build_sam3_image_model(
        variant=cfg["model"]["variant"],
        checkpoint=ckpt_path if os.path.exists(ckpt_path) else None,
    )

    if cfg["model"]["freeze_image_encoder"]:
        for p in model.image_encoder.parameters():
            p.requires_grad = False
        if is_main_process():
            print("[model] Image encoder frozen — saves ~6GB VRAM")

    if cfg["model"]["freeze_text_encoder"]:
        for p in model.text_encoder.parameters():
            p.requires_grad = False
        if is_main_process():
            print("[model] Text encoder frozen")

    if cfg["training"].get("gradient_checkpointing", False):
        if hasattr(model.image_encoder, "gradient_checkpointing_enable"):
            model.image_encoder.gradient_checkpointing_enable()
        elif hasattr(model, "set_gradient_checkpointing"):
            model.set_gradient_checkpointing(True)
        if is_main_process():
            print("[model] Gradient checkpointing enabled — saves ~2GB VRAM")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if is_main_process():
        print(f"[model] {trainable/1e6:.1f}M trainable / {total/1e6:.1f}M total params")

    return model.to(device)


# ─── optimizer & scheduler ──────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg: dict):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        params,
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    total_steps = cfg["training"]["epochs"] * steps_per_epoch
    warmup_steps = cfg["training"]["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─── data ───────────────────────────────────────────────────────────────────

def build_dataloader(cfg: dict, split: str, rank: int, world_size: int):
    is_train = split == "train"
    fmt = cfg["data"]["format"]
    categories = cfg["data"]["categories"]
    image_size = cfg["data"]["image_size"]

    if fmt == "coco":
        dataset = COCOSegDataset(
            image_dir=os.path.join(cfg["data"][f"{split}_dir"], "images"),
            ann_file=cfg["data"][f"{split}_ann"],
            categories=categories,
            image_size=image_size,
            is_train=is_train,
        )
    else:
        dataset = CustomMaskDataset(
            image_dir=os.path.join(cfg["data"][f"{split}_dir"], "images"),
            mask_dir=os.path.join(cfg["data"][f"{split}_dir"], "masks"),
            categories=categories,
            image_size=image_size,
            is_train=is_train,
        )

    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=is_train)
    else:
        sampler = None

    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        sampler=sampler,
        shuffle=(is_train and sampler is None),
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=is_train,
    )


# ─── single step ────────────────────────────────────────────────────────────

def forward_batch(model, batch: list, loss_fn: SegmentationLoss,
                  device: torch.device, processor):
    total_loss = torch.tensor(0.0, device=device)
    total_iou = 0.0
    n_valid = 0

    for sample in batch:
        image = sample["image"].unsqueeze(0).to(device)
        gt_masks = sample["masks"].to(device)
        boxes = sample["boxes"].to(device)
        text_prompts = sample["text_prompts"]

        state = processor.set_image(image)

        pred_masks_list = []
        for i, prompt in enumerate(text_prompts):
            out = processor.set_text_prompt(
                state=state,
                prompt=prompt,
                box=boxes[i].unsqueeze(0),
            )
            pred_masks_list.append(out["masks"][0])

        if not pred_masks_list:
            continue

        pred_masks = torch.stack(pred_masks_list)
        loss, iou = loss_fn(pred_masks, gt_masks)
        total_loss = total_loss + loss
        total_iou += iou
        n_valid += 1

    if n_valid == 0:
        return total_loss, 0.0
    return total_loss / n_valid, total_iou / n_valid


# ─── train / eval loops ─────────────────────────────────────────────────────

def train_one_epoch(model, processor, loader, optimizer, scheduler,
                    loss_fn, scaler, cfg, device, epoch, writer):
    model.train()
    precision = cfg["training"]["precision"]
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    accum_steps = cfg["training"].get("accumulation_steps", 1)

    if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)

    total_loss, total_iou, n_steps = 0.0, 0.0, 0
    pbar = tqdm(loader, disable=not is_main_process(), desc=f"Epoch {epoch}")

    optimizer.zero_grad()
    for step_idx, batch in enumerate(pbar):
        if batch is None:
            continue

        with torch.autocast("cuda", dtype=dtype):
            loss, iou = forward_batch(model, batch, loss_fn, device, processor)
            loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (step_idx + 1) % accum_steps == 0:
            if cfg["training"]["grad_clip"] > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * accum_steps
        total_iou += iou
        n_steps += 1

        pbar.set_postfix(
            loss=f"{loss.item() * accum_steps:.4f}",
            iou=f"{iou:.4f}",
            lr=f"{scheduler.get_last_lr()[0]:.2e}",
            vram=f"{torch.cuda.max_memory_allocated(device)/1e9:.1f}G",
        )

    avg_loss = total_loss / max(n_steps, 1)
    avg_iou = total_iou / max(n_steps, 1)
    if is_main_process() and writer:
        writer.add_scalar("train/loss", avg_loss, epoch)
        writer.add_scalar("train/iou", avg_iou, epoch)
        writer.add_scalar("train/lr", scheduler.get_last_lr()[0], epoch)
    return avg_loss, avg_iou


@torch.no_grad()
def evaluate(model, processor, loader, loss_fn, cfg, device, epoch, writer):
    model.eval()
    precision = cfg["training"]["precision"]
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16

    total_loss, total_iou, n_steps = 0.0, 0.0, 0
    for batch in tqdm(loader, disable=not is_main_process(), desc="  Eval"):
        if batch is None:
            continue
        with torch.autocast("cuda", dtype=dtype):
            loss, iou = forward_batch(model, batch, loss_fn, device, processor)
        total_loss += loss.item()
        total_iou += iou
        n_steps += 1

    avg_loss = total_loss / max(n_steps, 1)
    avg_iou = total_iou / max(n_steps, 1)
    if is_main_process() and writer:
        writer.add_scalar("val/loss", avg_loss, epoch)
        writer.add_scalar("val/iou", avg_iou, epoch)
    return avg_loss, avg_iou


# ─── checkpoint ─────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, val_iou, cfg):
    ckpt_dir = cfg["logging"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}_iou{val_iou:.4f}.pt")
    torch.save({
        "epoch": epoch,
        "model_state": raw_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_iou": val_iou,
    }, path)
    print(f"[checkpoint] saved → {path}")


# ─── VRAM monitor ───────────────────────────────────────────────────────────

def print_vram_usage(device):
    alloc = torch.cuda.memory_allocated(device) / 1e9
    reserved = torch.cuda.memory_reserved(device) / 1e9
    total = torch.cuda.get_device_properties(device).total_mem / 1e9
    print(f"[VRAM] allocated={alloc:.1f}G reserved={reserved:.1f}G total={total:.1f}G")


# ─── main ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/train.yaml")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    backend = cfg["distributed"].get("backend", "nccl")
    rank, local_rank, world_size = setup_distributed(backend)
    device = torch.device(f"cuda:{local_rank}")

    if is_main_process():
        os.makedirs(cfg["logging"]["log_dir"], exist_ok=True)
        os.makedirs(cfg["logging"]["checkpoint_dir"], exist_ok=True)
        mode = "DDP" if world_size > 1 else "single-GPU"
        gpu_name = torch.cuda.get_device_name(device)
        print(f"[init] mode={mode} world_size={world_size} device={gpu_name}")
        print(f"[init] precision={cfg['training']['precision']} "
              f"batch_size={cfg['training']['batch_size']}×{world_size} "
              f"accum={cfg['training'].get('accumulation_steps', 1)}")
        print_vram_usage(device)

    # model
    model = load_sam3_model(cfg, device)
    from sam3.model.sam3_image_processor import Sam3Processor
    processor = Sam3Processor(model)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # data
    train_loader = build_dataloader(cfg, "train", rank, world_size)
    val_loader = build_dataloader(cfg, "val", rank, world_size)

    # training components
    loss_fn = SegmentationLoss(
        dice_w=cfg["loss"]["dice_weight"],
        bce_w=cfg["loss"]["bce_weight"],
        iou_w=cfg["loss"]["iou_weight"],
    ).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    scaler = torch.GradScaler("cuda")

    start_epoch = 1
    best_iou = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_iou = ckpt.get("val_iou", 0.0)
        if is_main_process():
            print(f"[resume] from epoch {ckpt['epoch']}, iou={best_iou:.4f}")

    writer = None
    if is_main_process() and cfg["logging"]["tensorboard"]:
        writer = SummaryWriter(cfg["logging"]["log_dir"])

    if is_main_process():
        print_vram_usage(device)
        print(f"\n{'='*60}")
        print(f"Starting training: epochs {start_epoch}→{cfg['training']['epochs']}")
        print(f"{'='*60}\n")

    for epoch in range(start_epoch, cfg["training"]["epochs"] + 1):
        t0 = time.time()
        train_loss, train_iou = train_one_epoch(
            model, processor, train_loader, optimizer, scheduler,
            loss_fn, scaler, cfg, device, epoch, writer
        )

        val_loss, val_iou = 0.0, 0.0
        if epoch % cfg["logging"]["eval_every_n_epochs"] == 0:
            val_loss, val_iou = evaluate(
                model, processor, val_loader, loss_fn, cfg, device, epoch, writer
            )

        if is_main_process():
            elapsed = time.time() - t0
            print(f"Epoch {epoch:3d} | train loss={train_loss:.4f} iou={train_iou:.4f} "
                  f"| val loss={val_loss:.4f} iou={val_iou:.4f} | {elapsed:.0f}s")

            if epoch % cfg["logging"]["save_every_n_epochs"] == 0 or val_iou > best_iou:
                save_checkpoint(model, optimizer, epoch, val_iou, cfg)
                best_iou = max(best_iou, val_iou)

        # 定期清理显存碎片
        if epoch % 5 == 0:
            torch.cuda.empty_cache()

    if writer:
        writer.close()
    cleanup_distributed()
    if is_main_process():
        print(f"\nDone. Best IoU: {best_iou:.4f}")


if __name__ == "__main__":
    main()
