"""Loss functions (Section III-F)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import probs_to_region_probs


def soft_dice_loss(prob, target, eps=1e-5):
    prob = prob.reshape(prob.shape[0], -1)
    target = target.reshape(target.shape[0], -1).float()
    dice = (2.0 * (prob * target).sum(1) + eps) / (prob.sum(1) + target.sum(1) + eps)
    return 1.0 - dice.mean()


class RegionDiceCELoss(nn.Module):
    """Cross-entropy over the four classes (Eq. 12) + soft Dice averaged over WT, TC and ET (Eqs. 13-15)."""

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, labels):
        ce = self.ce(logits, labels.long())
        regions = probs_to_region_probs(F.softmax(logits, dim=1))
        ncr, ed, et = labels == 1, labels == 2, labels == 3
        gt = {"WT": ncr | ed | et, "TC": ncr | et, "ET": et}
        dice = torch.stack([soft_dice_loss(regions[r], gt[r]) for r in ("WT", "TC", "ET")]).mean()
        return ce + dice


def localizer_loss(logits, target):
    """Binary cross-entropy + soft Dice on the 64^3 whole-tumor mask."""
    logits, target = logits.float(), target.float().unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3, 4))
    dice = (2 * inter + 1.0) / (prob.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4)) + 1.0)
    return bce + (1.0 - dice.mean())
