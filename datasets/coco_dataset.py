"""
datasets/coco_dataset.py

COCO-format dataset loader for RetinaNet training.

Supports any dataset exported in COCO JSON format (the de facto standard for
object detection datasets). Compatible with Roboflow, CVAT, and labelme exports.
"""

import os
import json
import logging
from typing import Optional, Callable, List, Dict, Tuple

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image

logger = logging.getLogger(__name__)


# ── Default Transforms ────────────────────────────────────────────────────────

def get_default_transforms(image_size: int = 640) -> T.Compose:
    """
    Default training transforms: resize, to-tensor, ImageNet normalisation.

    Args:
        image_size (int): Target square image size (H=W). Default: 640.

    Returns:
        torchvision.transforms.Compose
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class COCODetectionDataset(Dataset):
    """
    COCO-format object detection dataset.

    Expects:
        - An image directory containing the JPEG/PNG files.
        - A COCO-format JSON annotation file with keys:
            'images', 'annotations', 'categories'.

    Annotation bbox format: [x, y, width, height] → internally converted to
    [x1, y1, x2, y2] (corner format) for compatibility with RetinaNet.

    Args:
        image_dir       (str):      Path to the folder containing images.
        annotation_path (str):      Path to the COCO-format JSON annotation file.
        transforms      (Callable): Image transforms to apply. If None, uses
                                    default resize + normalise pipeline.
        image_size      (int):      Image resize target (used only when transforms
                                    is None). Default: 640.

    Example::

        dataset = COCODetectionDataset(
            image_dir="data/train",
            annotation_path="data/train/_annotations.coco.json",
        )
        image, target = dataset[0]
        # target: {"boxes": Tensor[M,4], "labels": Tensor[M]}
    """

    def __init__(
        self,
        image_dir: str,
        annotation_path: str,
        transforms: Optional[Callable] = None,
        image_size: int = 640,
    ):
        self.image_dir = image_dir
        self.transforms = transforms or get_default_transforms(image_size)

        # ── Load COCO JSON ────────────────────────────────────────────────
        if not os.path.isfile(annotation_path):
            raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

        with open(annotation_path, "r") as f:
            coco = json.load(f)

        self.images: List[Dict] = coco["images"]
        self.categories: List[Dict] = coco["categories"]

        # Build lookup: image_id → list of annotation dicts
        self._id_to_annots: Dict[int, List[Dict]] = {}
        for ann in coco.get("annotations", []):
            self._id_to_annots.setdefault(ann["image_id"], []).append(ann)

        # Build lookup: image_id → filename
        self._id_to_filename: Dict[int, str] = {
            img["id"]: img["file_name"] for img in self.images
        }

        # Category id → contiguous index mapping
        sorted_cats = sorted(self.categories, key=lambda c: c["id"])
        self.cat_id_to_label: Dict[int, int] = {
            cat["id"]: i + 1 for i, cat in enumerate(sorted_cats)
        }
        self.label_to_cat_name: Dict[int, str] = {
            i + 1: cat["name"] for i, cat in enumerate(sorted_cats)
        }
        self.num_classes = len(sorted_cats)

        logger.info(
            f"[COCODetectionDataset] Loaded {len(self.images)} images, "
            f"{self.num_classes} classes from:\n  {annotation_path}"
        )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Returns:
            image  (Tensor): [3, H, W] normalised image tensor.
            target (dict):   {"boxes": Tensor[M,4], "labels": Tensor[M]}
                             boxes in (x1, y1, x2, y2) corner format.
                             Returns empty tensors if image has no annotations.
        """
        img_info = self.images[idx]
        img_id   = img_info["id"]
        filename = self._id_to_filename[img_id]
        img_path = os.path.join(self.image_dir, filename)

        # ── Load image ────────────────────────────────────────────────────
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = Image.open(img_path).convert("RGB")

        # ── Parse annotations ─────────────────────────────────────────────
        annots = self._id_to_annots.get(img_id, [])
        boxes, labels = [], []
        for ann in annots:
            # Skip crowd annotations
            if ann.get("iscrowd", 0):
                continue
            x, y, w, h = ann["bbox"]
            # Skip degenerate boxes
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label[ann["category_id"]])

        boxes  = torch.tensor(boxes,  dtype=torch.float32) if boxes  else torch.zeros((0, 4))
        labels = torch.tensor(labels, dtype=torch.long)    if labels else torch.zeros((0,), dtype=torch.long)

        # ── Apply transforms ──────────────────────────────────────────────
        image = self.transforms(image)

        return image, {"boxes": boxes, "labels": labels}

    def get_class_names(self) -> List[str]:
        """Return an ordered list of class name strings (index = label - 1)."""
        return [self.label_to_cat_name[i + 1] for i in range(self.num_classes)]


# ── Collate Function ──────────────────────────────────────────────────────────

def collate_fn(batch: list) -> Tuple[torch.Tensor, list]:
    """
    Custom collate function for DataLoader.

    Stacks images into a single tensor and keeps targets as a list of dicts
    (since each image may have a different number of ground-truth boxes).

    Args:
        batch (list): List of (image_tensor, target_dict) tuples from __getitem__.

    Returns:
        Tuple:
            images  (Tensor): [B, 3, H, W] stacked image batch.
            targets (list):   List of B target dicts with 'boxes' and 'labels'.
    """
    images  = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets
