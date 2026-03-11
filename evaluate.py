"""
evaluate.py

COCO-style evaluation script for RetinaNet.

Computes per-class Average Precision (AP) and mean AP (mAP) at IoU=0.5
on a COCO-format validation set.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pth \\
                       --image-dir data/val/images \\
                       --annot-path data/val/_annotations.coco.json
"""

import os
import argparse
import logging
from collections import defaultdict

import torch
import torchvision.ops as ops
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.retinanet import RetinaNet
from datasets.coco_dataset import COCODetectionDataset, collate_fn

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)


# ── Argument Parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RetinaNet on a COCO dataset")
    parser.add_argument("--checkpoint",  type=str, required=True,
                        help="Path to model checkpoint (.pth).")
    parser.add_argument("--image-dir",   type=str, required=True,
                        help="Path to validation images directory.")
    parser.add_argument("--annot-path",  type=str, required=True,
                        help="Path to COCO-format annotation JSON.")
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Number of foreground classes (auto-detected if omitted).")
    parser.add_argument("--batch-size",  type=int, default=4)
    parser.add_argument("--image-size",  type=int, default=640)
    parser.add_argument("--score-thresh",type=float, default=0.05)
    parser.add_argument("--nms-thresh",  type=float, default=0.5)
    parser.add_argument("--iou-thresh",  type=float, default=0.5,
                        help="IoU threshold for TP/FP matching. Default: 0.5.")
    return parser.parse_args()


# ── Per-class AP Computation ──────────────────────────────────────────────────

def compute_ap_per_class(
    all_preds: list,
    all_gts: list,
    iou_thresh: float = 0.5,
    num_classes: int = 80,
) -> dict:
    """
    Compute Average Precision (AP) per class using the VOC 2010+ method.

    Args:
        all_preds  (list): List of dicts per image:
                           {"boxes": Tensor[K,4], "scores": Tensor[K], "labels": Tensor[K]}.
        all_gts    (list): List of dicts per image:
                           {"boxes": Tensor[M,4], "labels": Tensor[M]}.
        iou_thresh (float): IoU threshold for TP assignment. Default: 0.5.
        num_classes (int): Total number of foreground classes.

    Returns:
        dict: {class_index: ap_value, ..., "mAP": mean_ap}
    """
    # Collect predictions per class: list of (score, is_tp)
    class_preds  = defaultdict(list)  # class_id → [(score, is_tp)]
    class_n_gts  = defaultdict(int)   # class_id → total GT count

    for preds, gts in zip(all_preds, all_gts):
        gt_boxes  = gts["boxes"]
        gt_labels = gts["labels"]
        matched   = set()  # Track which GTs have been matched

        # Count GTs per class
        for lbl in gt_labels.tolist():
            class_n_gts[lbl] += 1

        if len(preds["boxes"]) == 0:
            continue

        # Sort predictions by descending score
        order  = preds["scores"].argsort(descending=True)
        p_boxes  = preds["boxes"][order]
        p_scores = preds["scores"][order]
        p_labels = preds["labels"][order]

        for pb, ps, pl in zip(p_boxes, p_scores, p_labels):
            pl = pl.item()
            # Find GTs of the same class
            gt_mask = gt_labels == pl
            if not gt_mask.any():
                class_preds[pl].append((ps.item(), 0))  # FP
                continue

            gt_boxes_cls = gt_boxes[gt_mask]
            gt_indices   = gt_mask.nonzero(as_tuple=False).squeeze(1)

            iou = ops.box_iou(pb.unsqueeze(0), gt_boxes_cls)  # [1, M]
            max_iou, max_idx = iou[0].max(dim=0)
            global_idx = gt_indices[max_idx].item()

            if max_iou >= iou_thresh and global_idx not in matched:
                class_preds[pl].append((ps.item(), 1))  # TP
                matched.add(global_idx)
            else:
                class_preds[pl].append((ps.item(), 0))  # FP

    # Compute AP per class
    ap_per_class = {}
    for cls_id in range(1, num_classes + 1):
        n_gt = class_n_gts.get(cls_id, 0)
        if n_gt == 0:
            ap_per_class[cls_id] = float("nan")
            continue

        preds_cls = sorted(class_preds.get(cls_id, []), key=lambda x: -x[0])
        if not preds_cls:
            ap_per_class[cls_id] = 0.0
            continue

        tp_cumsum = 0
        fp_cumsum = 0
        precisions, recalls = [], []
        for _, is_tp in preds_cls:
            if is_tp:
                tp_cumsum += 1
            else:
                fp_cumsum += 1
            prec = tp_cumsum / (tp_cumsum + fp_cumsum)
            rec  = tp_cumsum / n_gt
            precisions.append(prec)
            recalls.append(rec)

        # Compute area under PR curve using trapezoidal rule
        prec_t = torch.tensor(precisions)
        rec_t  = torch.tensor(recalls)
        ap_per_class[cls_id] = torch.trapezoid(prec_t, rec_t).item()

    valid_aps = [v for v in ap_per_class.values() if not (v != v)]  # exclude nan
    ap_per_class["mAP"] = sum(valid_aps) / len(valid_aps) if valid_aps else 0.0

    return ap_per_class


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────────
    dataset = COCODetectionDataset(
        image_dir=args.image_dir,
        annotation_path=args.annot_path,
        image_size=args.image_size,
    )
    num_classes = args.num_classes or dataset.num_classes
    class_names = dataset.get_class_names()
    logger.info(f"Evaluating on {len(dataset)} images, {num_classes} classes.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    model = RetinaNet(
        num_classes=num_classes,
        pretrained_backbone=False,
        score_thresh=args.score_thresh,
        nms_thresh=args.nms_thresh,
    ).to(device)

    state = torch.load(args.checkpoint, map_location=device)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    logger.info(f"Loaded checkpoint: {args.checkpoint}")

    # ── Inference Loop ────────────────────────────────────────────────────
    all_preds = []
    all_gts   = []

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Evaluating", unit="batch"):
            images = images.to(device)
            results = model(images)

            for result, target in zip(results, targets):
                all_preds.append({k: v.cpu() if isinstance(v, torch.Tensor) else v
                                  for k, v in result.items()})
                all_gts.append({k: v.cpu() for k, v in target.items()})

    # ── Compute Metrics ───────────────────────────────────────────────────
    logger.info("Computing AP per class...")
    ap_dict = compute_ap_per_class(all_preds, all_gts, args.iou_thresh, num_classes)

    print("\n" + "=" * 50)
    print(f"  Evaluation Results  (IoU threshold = {args.iou_thresh})")
    print("=" * 50)
    for cls_id in range(1, num_classes + 1):
        ap  = ap_dict.get(cls_id, float("nan"))
        name = class_names[cls_id - 1] if cls_id - 1 < len(class_names) else str(cls_id)
        ap_str = f"{ap:.4f}" if ap == ap else "  N/A "
        print(f"  Class {cls_id:>3} ({name:<20}): AP = {ap_str}")

    print("-" * 50)
    print(f"  mAP@{args.iou_thresh} = {ap_dict['mAP']:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
