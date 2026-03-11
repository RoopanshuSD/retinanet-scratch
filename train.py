"""
train.py

Training script for RetinaNet.

Supports configuration via a YAML config file and command-line argument overrides.
Includes checkpoint saving (every epoch + best model), basic training metrics,
and a cosine annealing learning rate scheduler.

Usage:
    # Train with default config
    python train.py

    # Train with custom config
    python train.py --config configs/config.yaml

    # Override specific settings
    python train.py --epochs 20 --batch-size 8 --lr 1e-4
"""

import os
import sys
import logging
import argparse
import yaml
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.retinanet import RetinaNet
from losses.focal_loss import RetinaNetLoss
from utils.box_ops import match_anchors
from datasets.coco_dataset import COCODetectionDataset, collate_fn

# ── Logging Setup ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Argument Parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train RetinaNet from scratch")
    parser.add_argument("--config",      type=str,   default="configs/config.yaml",
                        help="Path to YAML config file.")
    parser.add_argument("--image-dir",   type=str,   default=None,
                        help="Override: path to training images directory.")
    parser.add_argument("--annot-path",  type=str,   default=None,
                        help="Override: path to COCO annotation JSON.")
    parser.add_argument("--epochs",      type=int,   default=None,
                        help="Override: number of training epochs.")
    parser.add_argument("--batch-size",  type=int,   default=None,
                        help="Override: training batch size.")
    parser.add_argument("--lr",          type=float, default=None,
                        help="Override: initial learning rate.")
    parser.add_argument("--num-classes", type=int,   default=None,
                        help="Override: number of foreground classes.")
    parser.add_argument("--checkpoint",  type=str,   default=None,
                        help="Resume training from this checkpoint path.")
    parser.add_argument("--no-pretrain", action="store_true",
                        help="Disable ImageNet-pretrained backbone.")
    return parser.parse_args()


# ── Config Loading ────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """Load YAML config and return as a flat dict."""
    if not os.path.isfile(config_path):
        logger.warning(f"Config file not found at {config_path}. Using defaults.")
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def merge_config(cfg: dict, args) -> dict:
    """Override config values with any command-line arguments provided."""
    overrides = {
        "image_dir":   args.image_dir,
        "annot_path":  args.annot_path,
        "epochs":      args.epochs,
        "batch_size":  args.batch_size,
        "lr":          args.lr,
        "num_classes": args.num_classes,
    }
    for key, val in overrides.items():
        if val is not None:
            cfg[key] = val
    return cfg


# ── Training Step ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: RetinaNet,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    loss_fn: RetinaNetLoss,
    device: torch.device,
    epoch: int,
) -> dict:
    """
    Run one full training epoch.

    Args:
        model      (RetinaNet):   The model in training mode.
        dataloader (DataLoader):  Training data loader.
        optimizer  (Optimizer):   Gradient optimiser.
        loss_fn    (RetinaNetLoss): Combined cls + reg loss.
        device     (torch.device): 'cuda' or 'cpu'.
        epoch      (int):          Current epoch number (for logging).

    Returns:
        dict: {'total_loss', 'cls_loss', 'reg_loss'} — epoch averages.
    """
    model.train()
    total_loss_sum = 0.0
    cls_loss_sum   = 0.0
    reg_loss_sum   = 0.0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", unit="batch", leave=False)
    for images, targets in pbar:
        images = images.to(device)

        optimizer.zero_grad()

        # Forward pass → raw predictions + anchors
        cls_preds, reg_preds, anchors = model(images)

        # Compute per-image loss and accumulate
        batch_cls_loss = torch.tensor(0.0, device=device)
        batch_reg_loss = torch.tensor(0.0, device=device)

        for i in range(len(images)):
            gt_boxes  = targets[i]["boxes"].to(device)
            gt_labels = targets[i]["labels"].to(device)

            cls_target, reg_target = match_anchors(
                anchors, gt_boxes, gt_labels
            )
            cls_loss, reg_loss = loss_fn(
                cls_preds[i], reg_preds[i], cls_target, reg_target
            )
            batch_cls_loss += cls_loss
            batch_reg_loss += reg_loss

        # Average over batch
        batch_cls_loss /= len(images)
        batch_reg_loss /= len(images)
        loss = batch_cls_loss + batch_reg_loss

        loss.backward()
        # Gradient clipping prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss_sum += loss.item()
        cls_loss_sum   += batch_cls_loss.item()
        reg_loss_sum   += batch_reg_loss.item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "cls":  f"{batch_cls_loss.item():.4f}",
            "reg":  f"{batch_reg_loss.item():.4f}",
        })

    n = len(dataloader)
    return {
        "total_loss": total_loss_sum / n,
        "cls_loss":   cls_loss_sum   / n,
        "reg_loss":   reg_loss_sum   / n,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = merge_config(load_config(args.config), args)

    # ── Config values ─────────────────────────────────────────────────────
    image_dir   = cfg.get("image_dir",   "data/train/images")
    annot_path  = cfg.get("annot_path",  "data/train/_annotations.coco.json")
    num_classes = cfg.get("num_classes", 80)
    num_epochs  = cfg.get("epochs",      10)
    batch_size  = cfg.get("batch_size",  4)
    lr          = cfg.get("lr",          1e-4)
    weight_decay= cfg.get("weight_decay",1e-4)
    image_size  = cfg.get("image_size",  640)
    checkpoint_dir = cfg.get("checkpoint_dir", "checkpoints")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"num_classes={num_classes}, epochs={num_epochs}, batch={batch_size}, lr={lr}")

    # ── Dataset & Loader ──────────────────────────────────────────────────
    logger.info(f"Loading dataset from: {image_dir}")
    train_dataset = COCODetectionDataset(
        image_dir=image_dir,
        annotation_path=annot_path,
        image_size=image_size,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg.get("num_workers", 2),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    logger.info(f"Dataset: {len(train_dataset)} images loaded.")

    # ── Model ─────────────────────────────────────────────────────────────
    pretrained = not args.no_pretrain
    model = RetinaNet(num_classes=num_classes, pretrained_backbone=pretrained).to(device)
    logger.info(f"RetinaNet initialised (pretrained backbone: {pretrained})")

    # Resume from checkpoint if specified
    start_epoch = 1
    if args.checkpoint and os.path.isfile(args.checkpoint):
        logger.info(f"Resuming from checkpoint: {args.checkpoint}")
        state = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state.get("model_state_dict", state))
        start_epoch = state.get("epoch", 0) + 1

    # ── Optimizer & Scheduler ─────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=lr * 0.01
    )

    # ── Loss ──────────────────────────────────────────────────────────────
    loss_fn = RetinaNetLoss(
        alpha=cfg.get("focal_alpha", 0.25),
        gamma=cfg.get("focal_gamma", 2.0),
    )

    # ── Training Loop ────────────────────────────────────────────────────
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(start_epoch, num_epochs + 1):
        metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, epoch)
        scheduler.step()

        logger.info(
            f"Epoch [{epoch:>3}/{num_epochs}]  "
            f"Total: {metrics['total_loss']:.4f}  "
            f"Cls: {metrics['cls_loss']:.4f}  "
            f"Reg: {metrics['reg_loss']:.4f}  "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        # ── Save checkpoint ────────────────────────────────────────────
        ckpt_path = os.path.join(checkpoint_dir, f"retinanet_epoch{epoch:03d}.pth")
        torch.save(
            {
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss":             metrics["total_loss"],
            },
            ckpt_path,
        )

        if metrics["total_loss"] < best_loss:
            best_loss = metrics["total_loss"]
            best_path = os.path.join(checkpoint_dir, "best_model.pth")
            torch.save(model.state_dict(), best_path)
            logger.info(f"  ★ New best model saved (loss={best_loss:.4f}) → {best_path}")

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
