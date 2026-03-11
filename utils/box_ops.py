"""
utils/box_ops.py

Bounding box operations for RetinaNet.

Includes:
    - IoU computation
    - Anchor-to-GT box encoding / decoding
    - Anchor matching (Bipartite matching with IoU thresholds)

All functions expect boxes in (x1, y1, x2, y2) corner format unless noted.
"""

import torch
import torchvision.ops as ops


# ── IoU ───────────────────────────────────────────────────────────────────────

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise Intersection-over-Union between two sets of boxes.

    Args:
        boxes1 (Tensor): [N, 4] boxes in (x1, y1, x2, y2) format.
        boxes2 (Tensor): [M, 4] boxes in (x1, y1, x2, y2) format.

    Returns:
        Tensor: [N, M] IoU matrix.
    """
    return ops.box_iou(boxes1, boxes2)


# ── Box Encoding (anchor → delta) ─────────────────────────────────────────────

def encode_boxes(anchors: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """
    Encode ground-truth boxes as deltas relative to anchor boxes.

    Encoding follows the standard RCNN convention:
        tx = (gx - ax) / aw
        ty = (gy - ay) / ah
        tw = log(gw / aw)
        th = log(gh / ah)

    where (ax, ay, aw, ah) are anchor centre and dimensions, and
    (gx, gy, gw, gh) are ground-truth centre and dimensions.

    Args:
        anchors  (Tensor): [N, 4] anchor boxes in (x1, y1, x2, y2).
        gt_boxes (Tensor): [N, 4] matched GT boxes in (x1, y1, x2, y2).

    Returns:
        Tensor: [N, 4] box deltas (tx, ty, tw, th).
    """
    # Anchor centre and size
    ax = (anchors[:, 0] + anchors[:, 2]) / 2
    ay = (anchors[:, 1] + anchors[:, 3]) / 2
    aw =  anchors[:, 2] - anchors[:, 0]
    ah =  anchors[:, 3] - anchors[:, 1]

    # GT centre and size
    gx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
    gy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
    gw =  gt_boxes[:, 2] - gt_boxes[:, 0]
    gh =  gt_boxes[:, 3] - gt_boxes[:, 1]

    tx = (gx - ax) / aw
    ty = (gy - ay) / ah
    tw = torch.log(gw / aw)
    th = torch.log(gh / ah)

    return torch.stack([tx, ty, tw, th], dim=1)  # [N, 4]


# ── Anchor Matching ────────────────────────────────────────────────────────────

def match_anchors(
    anchors: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    iou_high: float = 0.5,
    iou_low: float = 0.4,
) -> tuple:
    """
    Assign ground-truth boxes to anchors using IoU thresholds.

    Matching rules (following the RetinaNet paper):
        IoU ≥ iou_high  → positive  (cls_target = class label > 0)
        IoU <  iou_low  → negative  (cls_target = 0, background)
        iou_low ≤ IoU < iou_high → ignored (cls_target = -1)

    If there are no ground-truth boxes, all anchors are set to background.

    Args:
        anchors   (Tensor): [N, 4] anchor boxes in (x1, y1, x2, y2).
        gt_boxes  (Tensor): [M, 4] ground-truth boxes in (x1, y1, x2, y2).
        gt_labels (Tensor): [M]    ground-truth class labels (1-indexed).
        iou_high  (float):  IoU threshold for positive assignment. Default: 0.5.
        iou_low   (float):  IoU threshold for negative assignment. Default: 0.4.

    Returns:
        Tuple[Tensor, Tensor]:
            cls_targets (Tensor): [N] integer labels (-1=ignore, 0=bg, >0=class).
            reg_targets (Tensor): [N, 4] encoded box deltas (zero for non-positives).
    """
    N = anchors.size(0)
    cls_targets = torch.full((N,), -1, dtype=torch.long, device=anchors.device)
    reg_targets = torch.zeros((N, 4), dtype=torch.float32, device=anchors.device)

    # Edge case: no ground-truth objects in this image
    if gt_boxes.numel() == 0:
        cls_targets[:] = 0  # All anchors are background
        return cls_targets, reg_targets

    # Compute IoU matrix: [N, M]
    iou_matrix = box_iou(anchors, gt_boxes)

    # For each anchor, find best matching GT (max IoU)
    max_iou, best_gt_idx = iou_matrix.max(dim=1)  # [N]

    # Assign negatives (background)
    cls_targets[max_iou < iou_low] = 0

    # Assign positives
    pos_mask = max_iou >= iou_high
    matched_gt_boxes  = gt_boxes[best_gt_idx[pos_mask]]
    matched_gt_labels = gt_labels[best_gt_idx[pos_mask]]

    cls_targets[pos_mask] = matched_gt_labels
    reg_targets[pos_mask] = encode_boxes(anchors[pos_mask], matched_gt_boxes)

    # Note: anchors with iou_low <= IoU < iou_high remain -1 (ignored)
    return cls_targets, reg_targets
