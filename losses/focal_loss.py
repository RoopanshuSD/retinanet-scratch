"""
losses/focal_loss.py

Focal Loss and RetinaNet combined loss function.

Focal Loss was introduced in RetinaNet to address the extreme class imbalance
inherent in dense object detection, where the majority of anchors are background.

Key idea:
    FL(pt) = -α_t * (1 - pt)^γ * log(pt)

    - (1 - pt)^γ is the "modulating factor" that down-weights easy negatives.
    - α_t is a balancing factor: α for positives, (1-α) for negatives.
    - Typical values: γ=2.0, α=0.25.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Sigmoid Focal Loss for dense object detection.

    Compared to standard binary cross-entropy, focal loss dynamically
    down-weights the loss contribution from easy (well-classified) examples
    so that the model focuses training on hard misclassified examples.

    The loss is computed element-wise over all anchors and classes:
        FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    where p_t = sigmoid(logit) for positives, or 1 - sigmoid(logit) for negatives.

    Args:
        alpha (float): Weighting factor for the positive class. Default: 0.25.
        gamma (float): Focusing exponent. Higher γ = more focus on hard examples.
                       γ=0 reduces to standard cross-entropy. Default: 2.0.
        reduction (str): 'mean', 'sum', or 'none'. Default: 'mean'.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            preds   (Tensor): Raw logits — [*, C] where C = num_classes.
            targets (Tensor): Integer class labels — [*] (0 = background).

        Returns:
            Tensor: Scalar loss value (if reduction != 'none').
        """
        num_classes = preds.shape[-1]

        # One-hot encode targets: [*, C]
        targets_onehot = F.one_hot(targets, num_classes=num_classes).float()

        # Sigmoid probabilities
        probs = torch.sigmoid(preds)  # [*, C]

        # p_t: probability of the ground-truth class at each position
        pt = probs * targets_onehot + (1.0 - probs) * (1.0 - targets_onehot)

        # α_t: per-element alpha weighting
        alpha_t = self.alpha * targets_onehot + (1.0 - self.alpha) * (1.0 - targets_onehot)

        # Modulating factor: (1 - p_t)^γ
        modulating_factor = (1.0 - pt) ** self.gamma

        # Focal loss (numerically stable log via pt clamping)
        focal_loss = -alpha_t * modulating_factor * torch.log(pt.clamp(min=1e-8))

        # Sum over classes, then reduce over anchors
        loss = focal_loss.sum(dim=-1)  # [*]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class SmoothL1Loss(nn.Module):
    """
    Smooth L1 (Huber) Loss for bounding box regression.

    For anchor-to-GT delta regression. Smooth L1 is less sensitive to
    outliers than L2 and is standard practice in object detection.

        L(x) = 0.5 * x² / β       if |x| < β
                |x| - 0.5 * β      otherwise

    Args:
        beta (float):     Transition point between quadratic and linear regimes.
                          Default: 1.0.
        reduction (str):  'mean', 'sum', or 'none'. Default: 'mean'.
    """

    def __init__(self, beta: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            preds   (Tensor): Predicted box deltas — [*, 4].
            targets (Tensor): Target box deltas    — [*, 4].

        Returns:
            Tensor: Scalar loss value.
        """
        diff = torch.abs(preds - targets)
        loss = torch.where(
            diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            diff - 0.5 * self.beta,
        )    # [*, 4]
        loss = loss.sum(dim=-1)  # sum over 4 box coords → [*]

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class RetinaNetLoss(nn.Module):
    """
    Combined classification + regression loss for RetinaNet.

    Loss = focal_loss(cls_preds, cls_targets) + λ * smooth_l1(reg_preds, reg_targets)

    Anchors with cls_target == -1 are "ignored" (between 0.4 and 0.5 IoU)
    and excluded from both losses. Regression loss is only computed on
    positive anchors (cls_target > 0).

    The losses are normalised by the number of positive anchors in the batch
    (with a minimum of 1) to prevent vanishing gradients when positives are scarce.

    Args:
        alpha (float): Focal loss alpha. Default: 0.25.
        gamma (float): Focal loss gamma. Default: 2.0.
        beta  (float): Smooth L1 beta.  Default: 1.0.
        reg_weight (float): Weight applied to regression loss. Default: 1.0.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        beta: float = 1.0,
        reg_weight: float = 1.0,
    ):
        super().__init__()
        self.cls_loss_fn = FocalLoss(alpha=alpha, gamma=gamma, reduction="sum")
        self.reg_loss_fn = SmoothL1Loss(beta=beta, reduction="sum")
        self.reg_weight = reg_weight

    def forward(
        self,
        cls_preds: torch.Tensor,
        reg_preds: torch.Tensor,
        cls_targets: torch.Tensor,
        reg_targets: torch.Tensor,
    ):
        """
        Compute combined RetinaNet loss for one image.

        Args:
            cls_preds  (Tensor): [N, C]  — class logits for all anchors.
            reg_preds  (Tensor): [N, 4]  — box delta predictions for all anchors.
            cls_targets (Tensor): [N]    — class labels (-1 = ignore, 0 = background, >0 = class).
            reg_targets (Tensor): [N, 4] — box delta targets.

        Returns:
            Tuple[Tensor, Tensor]: (cls_loss, reg_loss) — both are scalar tensors.
        """
        # ── Classification Loss ────────────────────────────────────────────
        # Include all non-ignored anchors (background + positives)
        valid_mask = cls_targets != -1
        num_pos = (cls_targets > 0).sum().clamp(min=1).float()

        cls_loss = self.cls_loss_fn(cls_preds[valid_mask], cls_targets[valid_mask]) / num_pos

        # ── Regression Loss ────────────────────────────────────────────────
        # Only compute on positive anchors (matched to a ground-truth box)
        pos_mask = cls_targets > 0
        if pos_mask.sum() == 0:
            reg_loss = torch.tensor(0.0, device=reg_preds.device, requires_grad=True)
        else:
            reg_loss = self.reg_loss_fn(reg_preds[pos_mask], reg_targets[pos_mask]) / num_pos
            reg_loss = self.reg_weight * reg_loss

        return cls_loss, reg_loss
