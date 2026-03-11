"""
utils/visualization.py

Visualization utilities for RetinaNet object detection results.

Provides functions to draw predicted bounding boxes and ground-truth
annotations on images, supporting both PIL and matplotlib backends.
"""

import os
import random
import colorsys
from typing import Optional, List, Dict

import torch
from PIL import Image, ImageDraw, ImageFont


def _generate_colors(n: int) -> list:
    """Generate N visually distinct colours using HSV colour space."""
    colors = []
    for i in range(n):
        hue = i / max(n, 1)
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append(tuple(int(x * 255) for x in (r, g, b)))
    return colors


def draw_detections(
    image: Image.Image,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor,
    class_names: Optional[List[str]] = None,
    score_thresh: float = 0.3,
    line_width: int = 2,
) -> Image.Image:
    """
    Draw predicted bounding boxes and class labels on an image.

    Args:
        image       (PIL.Image): Input RGB image.
        boxes       (Tensor):    [K, 4] predicted boxes in (x1, y1, x2, y2).
        labels      (Tensor):    [K]    predicted class indices.
        scores      (Tensor):    [K]    confidence scores.
        class_names (list):      Optional list of class name strings.
                                 If None, class indices are displayed.
        score_thresh (float):   Minimum score to annotate. Default: 0.3.
        line_width  (int):      Bounding box line width. Default: 2.

    Returns:
        PIL.Image: Annotated image.
    """
    image = image.copy()
    draw = ImageDraw.Draw(image)

    # Try to load a readable font; fall back to PIL default
    try:
        font = ImageFont.truetype("arial.ttf", size=14)
        small_font = ImageFont.truetype("arial.ttf", size=12)
    except IOError:
        font = ImageFont.load_default()
        small_font = font

    # Generate colours per class
    num_classes = (labels.max().item() + 1) if labels.numel() > 0 else 80
    colors = _generate_colors(num_classes)

    if not isinstance(boxes, (list, torch.Tensor)) or len(boxes) == 0:
        return image

    for box, label, score in zip(boxes, labels, scores):
        score_val = score.item() if isinstance(score, torch.Tensor) else float(score)
        if score_val < score_thresh:
            continue

        label_idx = label.item() if isinstance(label, torch.Tensor) else int(label)
        color = colors[label_idx % len(colors)]

        # Box coordinates — ensure valid ordering
        x1, y1, x2, y2 = box.tolist()
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)

        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        # Build label text
        class_str = class_names[label_idx] if class_names and label_idx < len(class_names) else str(label_idx)
        text = f"{class_str}: {score_val:.2f}"

        # Draw label background for readability
        text_bbox = draw.textbbox((x1, y1 - 16), text, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1 - 16), text, fill="white", font=font)

    return image


def draw_ground_truth(
    image: Image.Image,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    class_names: Optional[List[str]] = None,
    line_width: int = 2,
) -> Image.Image:
    """
    Draw ground-truth bounding boxes on an image (for debugging and evaluation).

    Args:
        image       (PIL.Image): Input RGB image.
        boxes       (Tensor):    [M, 4] GT boxes in (x1, y1, x2, y2).
        labels      (Tensor):    [M]    GT class indices.
        class_names (list):      Optional class name strings.
        line_width  (int):       Bounding box line width. Default: 2.

    Returns:
        PIL.Image: Annotated image.
    """
    image = image.copy()
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", size=13)
    except IOError:
        font = ImageFont.load_default()

    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=line_width)
        label_idx = label.item() if isinstance(label, torch.Tensor) else int(label)
        class_str = class_names[label_idx] if class_names and label_idx < len(class_names) else str(label_idx)
        draw.text((x1, y1), f"GT: {class_str}", fill=(0, 255, 0), font=font)

    return image


def save_detection_result(
    image: Image.Image,
    result: Dict,
    output_path: str,
    class_names: Optional[List[str]] = None,
    score_thresh: float = 0.3,
) -> None:
    """
    Draw detections on an image and save to disk.

    Args:
        image        (PIL.Image): Input RGB image.
        result       (dict):     Dict with keys 'boxes', 'scores', 'labels'.
        output_path  (str):      File path to save the annotated image.
        class_names  (list):     Optional class name strings.
        score_thresh (float):    Minimum score threshold. Default: 0.3.
    """
    annotated = draw_detections(
        image=image,
        boxes=result.get("boxes", []),
        labels=result.get("labels", []),
        scores=result.get("scores", []),
        class_names=class_names,
        score_thresh=score_thresh,
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    annotated.save(output_path)
    print(f"[✓] Detection result saved to: {output_path}")
