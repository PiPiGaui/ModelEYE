import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
        pred = torch.sigmoid(pred)
        inter = (pred * target).sum(dim=(-2, -1))
        union = pred.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
        return 1.0 - ((2.0 * inter + eps) / (union + eps)).mean()


class IoULoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
        pred = torch.sigmoid(pred)
        inter = (pred * target).sum(dim=(-2, -1))
        union = (pred + target - pred * target).sum(dim=(-2, -1))
        iou = (inter + eps) / (union + eps)
        return 1.0 - iou.mean(), iou.mean().item()


class SegmentationLoss(nn.Module):
    def __init__(self, dice_w: float = 1.0, bce_w: float = 1.0, iou_w: float = 1.0):
        super().__init__()
        self.dice_w = dice_w
        self.bce_w = bce_w
        self.iou_w = iou_w
        self.dice = DiceLoss()
        self.iou_loss = IoULoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        """
        pred:   (N, H, W) — raw logits
        target: (N, H, W) — binary masks
        returns: (loss scalar, mean iou float)
        """
        bce = F.binary_cross_entropy_with_logits(pred, target)
        dice = self.dice(pred, target)
        iou_l, mean_iou = self.iou_loss(pred, target)

        loss = self.bce_w * bce + self.dice_w * dice + self.iou_w * iou_l
        return loss, mean_iou
