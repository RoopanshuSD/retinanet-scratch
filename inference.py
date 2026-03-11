"""
inference.py

Run RetinaNet inference on a single image or a directory of images.

Loads a trained checkpoint, runs detection, and saves annotated output images.

Usage:
    # Single image
    python inference.py --checkpoint checkpoints/best_model.pth \\
                        --image path/to/image.jpg

    # Directory of images
    python inference.py --checkpoint checkpoints/best_model.pth \\
                        --image-dir path/to/images/ \\
                        --output-dir results/

    # With COCO annotation for class names
    python inference.py --checkpoint checkpoints/best_model.pth \\
                        --image path/to/image.jpg \\
                        --annot-path data/val/_annotations.coco.json
"""

import os
import argparse
import json
import logging
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

from models.retinanet import RetinaNet
from utils.visualization import save_detection_result, draw_detections

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


# ── Argument Parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="RetinaNet Inference")
    parser.add_argument("--checkpoint",  type=str, required=True,
                        help="Path to trained model checkpoint (.pth).")
    parser.add_argument("--image",       type=str, default=None,
                        help="Path to a single input image.")
    parser.add_argument("--image-dir",   type=str, default=None,
                        help="Path to a directory of images for batch inference.")
    parser.add_argument("--output-dir",  type=str, default="results",
                        help="Directory to save annotated output images.")
    parser.add_argument("--annot-path",  type=str, default=None,
                        help="Optional COCO annotation JSON for class name lookup.")
    parser.add_argument("--num-classes", type=int, default=80,
                        help="Number of foreground classes.")
    parser.add_argument("--image-size",  type=int, default=640,
                        help="Input image size (resize to square). Default: 640.")
    parser.add_argument("--score-thresh",type=float, default=0.3,
                        help="Detection confidence threshold. Default: 0.3.")
    parser.add_argument("--nms-thresh",  type=float, default=0.5,
                        help="NMS IoU threshold. Default: 0.5.")
    parser.add_argument("--show",        action="store_true",
                        help="Display the annotated image after inference.")
    return parser.parse_args()


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_transform(image_size: int) -> T.Compose:
    """Standard ImageNet normalisation transform."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_class_names(annot_path: str) -> list:
    """Load class names from a COCO annotation JSON."""
    with open(annot_path, "r") as f:
        coco = json.load(f)
    categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
    return [cat["name"] for cat in categories]


def run_inference(
    model: RetinaNet,
    image_path: str,
    transform: T.Compose,
    device: torch.device,
) -> dict:
    """
    Run inference on a single image.

    Args:
        model      (RetinaNet): Trained model in eval mode.
        image_path (str):       Path to the input image.
        transform  (Compose):   Preprocessing transforms.
        device     (device):    Target device.

    Returns:
        dict: {"boxes": Tensor[K,4], "scores": Tensor[K], "labels": Tensor[K]}
    """
    image_pil = Image.open(image_path).convert("RGB")
    tensor    = transform(image_pil).unsqueeze(0).to(device)  # [1, 3, H, W]

    with torch.no_grad():
        results = model(tensor)

    return results[0], image_pil


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    if args.image is None and args.image_dir is None:
        raise ValueError("Must provide --image or --image-dir.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Class names ───────────────────────────────────────────────────────
    class_names = None
    num_classes = args.num_classes
    if args.annot_path and os.path.isfile(args.annot_path):
        class_names = load_class_names(args.annot_path)
        num_classes = len(class_names)
        logger.info(f"Loaded {num_classes} class names from annotation file.")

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
    logger.info(f"Model loaded from: {args.checkpoint}")

    transform = build_transform(args.image_size)
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Collect image paths ───────────────────────────────────────────────
    image_paths = []
    if args.image:
        image_paths = [args.image]
    elif args.image_dir:
        image_paths = [
            str(p) for p in Path(args.image_dir).iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        logger.info(f"Found {len(image_paths)} images in: {args.image_dir}")

    # ── Inference loop ────────────────────────────────────────────────────
    for img_path in image_paths:
        logger.info(f"Processing: {img_path}")
        result, image_pil = run_inference(model, img_path, transform, device)

        n_det = len(result["boxes"]) if isinstance(result["boxes"], torch.Tensor) else 0
        logger.info(f"  Detections: {n_det}")

        if n_det > 0 and isinstance(result["scores"], torch.Tensor):
            for i, (box, lbl, scr) in enumerate(
                zip(result["boxes"], result["labels"], result["scores"])
            ):
                cls_name = class_names[lbl.item()] if class_names else str(lbl.item())
                logger.info(f"    [{i}] {cls_name}: {scr.item():.3f} | box={box.tolist()}")

        # Save annotated image
        out_name = os.path.join(args.output_dir, os.path.basename(img_path))
        save_detection_result(
            image=image_pil,
            result=result,
            output_path=out_name,
            class_names=class_names,
            score_thresh=args.score_thresh,
        )

        if args.show:
            annotated = draw_detections(
                image_pil, result.get("boxes", []),
                result.get("labels", []), result.get("scores", []),
                class_names=class_names, score_thresh=args.score_thresh,
            )
            annotated.show()

    logger.info(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
