"""Métriques de segmentation (par image, puis moyenne) : Dice, IoU, sensibilité, précision."""
import torch


@torch.no_grad()
def batch_metrics(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5, eps: float = 1e-7):
    """Retourne un dict de tenseurs (B,) : une valeur par image."""
    pred = (torch.sigmoid(logits) > thr).float()
    dims = (1, 2, 3)
    tp = (pred * target).sum(dims)
    fp = (pred * (1 - target)).sum(dims)
    fn = ((1 - pred) * target).sum(dims)
    return {
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "sensitivity": (tp + eps) / (tp + fn + eps),   # rappel : polypes retrouvés
        "precision": (tp + eps) / (tp + fp + eps),
    }


class MetricAccumulator:
    def __init__(self):
        self.sums, self.n = {}, 0

    def update(self, logits, target):
        m = batch_metrics(logits, target)
        for k, v in m.items():
            self.sums[k] = self.sums.get(k, 0.0) + v.sum().item()
        self.n += target.shape[0]

    def compute(self):
        return {k: v / max(self.n, 1) for k, v in self.sums.items()}
