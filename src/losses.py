"""Perte combinée Dice + BCE pour la segmentation binaire (logits en entrée)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """1 - Dice, calculé par image puis moyenné sur le batch. logits/target : (B,1,H,W)."""
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    inter = (p * target).sum(dims)
    denom = p.sum(dims) + target.sum(dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


class DiceBCELoss(nn.Module):
    """L = w_bce * BCE + w_dice * Dice (BCEWithLogits : stable numériquement)."""

    def __init__(self, w_bce: float = 1.0, w_dice: float = 1.0):
        super().__init__()
        self.w_bce, self.w_dice = w_bce, w_dice

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        dice = dice_loss(logits, target)
        return self.w_bce * bce + self.w_dice * dice, bce.detach(), dice.detach()
