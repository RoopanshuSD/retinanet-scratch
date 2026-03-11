# RetinaNet from Scratch in PyTorch

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)

**A clean, production-quality implementation of RetinaNet built entirely from scratch in PyTorch.**

</div>

---

## Overview

**RetinaNet** is a one-stage object detection model introduced by Lin et al. in
[Focal Loss for Dense Object Detection (ICCV 2017)](https://arxiv.org/abs/1708.02002).
It achieves accuracy competitive with two-stage detectors (like Faster R-CNN) while
retaining the speed advantage of single-stage approaches, by addressing the class
imbalance problem with **Focal Loss**.

This repository implements every component from first principles — backbone, FPN,
anchor generation, prediction heads, focal loss, and post-processing — with
clean, documented PyTorch code.

---

## System Architecture

```
Input Image  [B, 3, H, W]
      │
      ▼
┌─────────────────────────┐
│   ResNet-50 Backbone    │  ← Pretrained on ImageNet
│                         │
│   C3 [B,  512, H/8,  W/8]
│   C4 [B, 1024, H/16, W/16]
│   C5 [B, 2048, H/32, W/32]
└────────────┬────────────┘
             │
      ▼ (lateral 1×1 convs + top-down upsampling)
┌─────────────────────────┐
│  Feature Pyramid Network│
│  (FPN)                  │
│                         │
│  P3 [B, 256, H/8,   ...] ← stride 8
│  P4 [B, 256, H/16,  ...] ← stride 16
│  P5 [B, 256, H/32,  ...] ← stride 32
│  P6 [B, 256, H/64,  ...] ← stride 64
│  P7 [B, 256, H/128, ...] ← stride 128
└────────────┬────────────┘
             │
     ┌───────┴───────┐
     │               │
     ▼               ▼
┌──────────┐   ┌──────────┐
│  Class   │   │   Box    │
│  Head    │   │   Head   │
│ (4×conv) │   │ (4×conv) │
│          │   │          │
│[B,N,K]   │   │[B,N,4]   │
└──────────┘   └──────────┘
     │               │
     └───────┬───────┘
             │
      ▼ (anchor decode + NMS)
  Final Detections
  {"boxes", "scores", "labels"}
```

### Components

| Component | File | Description |
|---|---|---|
| **Backbone** | `models/backbone.py` | ResNet-50, outputs multi-scale C3/C4/C5 features |
| **FPN** | `models/fpn.py` | Top-down feature pyramid with lateral connections |
| **Anchor Generator** | `models/anchors.py` | Tiled anchors: 3 ratios × 3 scales = 9 per location |
| **Classification Head** | `models/heads.py` | Shared 4-layer conv subnet → class logits |
| **Regression Head** | `models/heads.py` | Shared 4-layer conv subnet → box deltas |
| **Focal Loss** | `losses/focal_loss.py` | FL(pt) = −α(1−pt)^γ log(pt) |
| **Post-Processor** | `models/postprocess.py` | Box decoding + score filtering + NMS |
| **Anchor Matching** | `utils/box_ops.py` | IoU-based bipartite matching for training targets |
| **Dataset** | `datasets/coco_dataset.py` | COCO-format dataset loader |

---

## Full Training Pipeline

```
COCO JSON Dataset
      │
      ▼ datasets/coco_dataset.py
 (image, {boxes, labels})
      │
      ▼ models/backbone.py
  (C3, C4, C5) feature maps
      │
      ▼ models/fpn.py
  [P3, P4, P5, P6, P7]
      │
      ├────────────────────┐
      ▼                    ▼
 models/heads.py      models/heads.py
 (cls_preds)          (reg_preds)
  [B, N, K]            [B, N, 4]
      │                    │
      └────────┬───────────┘
               │
               ▼ utils/box_ops.py
   (anchor matching → cls_targets, reg_targets)
               │
               ▼ losses/focal_loss.py
        (cls_loss + reg_loss)
               │
               ▼
           .backward()
        optimizer.step()
```

---

## Features

- ✅ **RetinaNet implemented fully from scratch** — no torchvision detection APIs used
- ✅ **Feature Pyramid Network (FPN)** — P3 to P7 levels, top-down + bottom-up
- ✅ **Custom Anchor Generator** — 9 anchors per location (3 ratios × 3 octave scales)
- ✅ **Focal Loss** — with bias initialisation trick for training stability
- ✅ **Smooth L1 regression loss** — normalised by positive anchor count
- ✅ **COCO-format dataset** — works with Roboflow, CVAT, and labelme exports
- ✅ **Argparse + YAML config** — fully configurable without editing source
- ✅ **Resume from checkpoint** — continue interrupted training runs
- ✅ **Cosine LR scheduler + gradient clipping** — training best practices
- ✅ **Evaluation script** — per-class AP and mAP@0.5
- ✅ **Inference script** — single image or batch directory
- ✅ **Visualization utilities** — colour-coded bounding boxes with class labels

---

## Project Structure

```
RetinaNet_Project/
│
├── README.md                  ← You are here
├── requirements.txt           ← Python dependencies
├── .gitignore
│
├── configs/
│   └── config.yaml            ← Training hyperparameters
│
├── data/
│   └── README.md              ← Dataset setup instructions
│
├── models/                    ← Core model architecture
│   ├── backbone.py            ← ResNet-50 feature extractor
│   ├── fpn.py                 ← Feature Pyramid Network
│   ├── heads.py               ← Classification & regression heads
│   ├── anchors.py             ← Anchor box generator
│   ├── retinanet.py           ← Top-level model class
│   └── postprocess.py         ← Box decoding + NMS
│
├── losses/
│   └── focal_loss.py          ← Focal Loss + Smooth L1 + RetinaNetLoss
│
├── utils/
│   ├── box_ops.py             ← IoU, box encoding, anchor matching
│   └── visualization.py       ← Draw boxes on images
│
├── datasets/
│   └── coco_dataset.py        ← COCO-format dataset + collate_fn
│
├── train.py                   ← Training entry point
├── evaluate.py                ← mAP evaluation
├── inference.py               ← Single image / batch inference
│
├── notebooks/
│   └── demo.ipynb             ← Interactive demo
│
└── checkpoints/               ← Saved model weights (git-ignored)
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/retinanet-from-scratch.git
cd retinanet-from-scratch

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

> **GPU Note**: For CUDA support, install the appropriate torch version from
> [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Dataset Preparation

Prepare your data in COCO JSON format and place it under `data/`:

```
data/
├── train/
│   ├── images/
│   └── _annotations.coco.json
└── val/
    ├── images/
    └── _annotations.coco.json
```

See [`data/README.md`](data/README.md) for detailed instructions on downloading
COCO 2017, using Roboflow, or converting custom datasets.

Then update `configs/config.yaml`:
```yaml
image_dir:  "data/train/images"
annot_path: "data/train/_annotations.coco.json"
num_classes: 80           # Set to your class count
```

---

## Training

```bash
# Train with default config
python train.py

# Train with a custom config
python train.py --config configs/config.yaml

# Override hyperparameters at command line
python train.py --epochs 30 --batch-size 8 --lr 5e-5 --num-classes 6

# Resume from a checkpoint
python train.py --checkpoint checkpoints/retinanet_epoch010.pth
```

Training logs example:
```
[10:23:01] INFO — Using device: cuda
[10:23:02] INFO — Dataset: 3674 images loaded.
[10:23:05] INFO — Epoch [  1/20]  Total: 1.8432  Cls: 1.2104  Reg: 0.6328  LR: 1.00e-04
[10:25:12] INFO — ★ New best model saved (loss=1.8432) → checkpoints/best_model.pth
```

---

## Evaluation

```bash
python evaluate.py \
  --checkpoint checkpoints/best_model.pth \
  --image-dir  data/val/images \
  --annot-path data/val/_annotations.coco.json
```

Output example:
```
==================================================
  Evaluation Results  (IoU threshold = 0.5)
==================================================
  Class   1 (car                 ): AP = 0.6812
  Class   2 (truck               ): AP = 0.5234
  Class   3 (person              ): AP = 0.4891
--------------------------------------------------
  mAP@0.5 = 0.5646
==================================================
```

---

## Inference

```bash
# Run on a single image
python inference.py \
  --checkpoint checkpoints/best_model.pth \
  --image      data/test/images/frame_0001.jpg \
  --annot-path data/val/_annotations.coco.json \
  --score-thresh 0.3

# Run on a directory of images
python inference.py \
  --checkpoint checkpoints/best_model.pth \
  --image-dir  data/test/images/ \
  --output-dir results/ \
  --score-thresh 0.3
```

Annotated images are saved to `results/` with colour-coded bounding boxes and
class labels.

---

## Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `image_size` | 640 | Input resolution (square) |
| `batch_size` | 4 | Training batch size |
| `lr` | 1e-4 | Initial learning rate (AdamW) |
| `epochs` | 20 | Training epochs |
| `focal_alpha` | 0.25 | Focal loss α (pos/neg balance) |
| `focal_gamma` | 2.0 | Focal loss γ (hard example focus) |
| `score_thresh` | 0.3 | Confidence threshold for inference |
| `nms_thresh` | 0.5 | NMS IoU threshold |

---

## Results

Expected performance on the COCO `val2017` split with ResNet-50 + FPN backbone,
trained for 12 epochs (1× schedule):

| Backbone | Epochs | mAP@0.5 |
|---|---|---|
| ResNet-50 + FPN | 12 | ~36% |

> *Results vary with dataset, class count, image resolution, and training duration.
> Run `evaluate.py` to measure performance on your specific dataset.*

---

## Future Extensions

- [ ] ResNet-101 / ResNeXt backbone support
- [ ] Data augmentation (horizontal flip, multi-scale training, mosaic)
- [ ] COCO API integration for official AP metrics
- [ ] Mixed precision training (`torch.cuda.amp`)
- [ ] TensorBoard / Weights & Biases logging
- [ ] ONNX export for deployment

---

## References

1. **RetinaNet**: Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, Piotr Dollár.
   *Focal Loss for Dense Object Detection.* ICCV 2017.
   [arXiv:1708.02002](https://arxiv.org/abs/1708.02002)

2. **FPN**: Tsung-Yi Lin, Dollár, Girshick, He, et al.
   *Feature Pyramid Networks for Object Detection.* CVPR 2017.
   [arXiv:1612.03144](https://arxiv.org/abs/1612.03144)

3. **ResNet**: Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun.
   *Deep Residual Learning for Image Recognition.* CVPR 2016.
   [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)

---

## License

This project is released under the [MIT License](LICENSE).
