"""
models/retinanet.py

Top-level RetinaNet model that wires together:
    backbone → FPN → anchor generator → classification head → regression head

During training  → returns raw logits + anchors for external loss computation.
During inference → returns post-processed detections (boxes, scores, labels).

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

import torch
import torch.nn as nn

from models.backbone import ResNetBackbone
from models.fpn import FeaturePyramidNetwork
from models.anchors import AnchorGenerator
from models.heads import ClassificationHead, RegressionHead
from models.postprocess import PostProcessor


class RetinaNet(nn.Module):
    """
    RetinaNet one-stage object detector implemented from scratch in PyTorch.

    The model consists of:
        1. ResNet-50 backbone  → multi-scale feature maps {C3, C4, C5}
        2. Feature Pyramid Network (FPN) → {P3, P4, P5, P6, P7}
        3. Anchor Generator    → dense anchor boxes tiled over all pyramid levels
        4. Classification Head → per-anchor class probability logits
        5. Regression Head     → per-anchor box delta predictions

    Args:
        num_classes (int): Number of foreground object classes (excluding background).
        pretrained_backbone (bool): Whether to initialise the backbone from
                                    ImageNet-pretrained weights. Default: True.
        score_thresh (float): Minimum score threshold to keep a detection. Default: 0.05.
        nms_thresh (float):   IoU threshold for Non-Maximum Suppression. Default: 0.5.
        detections_per_img (int): Maximum number of detections returned per image. Default: 100.
    """

    def __init__(
        self,
        num_classes: int = 80,
        pretrained_backbone: bool = True,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        detections_per_img: int = 100,
    ):
        super().__init__()

        self.backbone = ResNetBackbone(pretrained=pretrained_backbone)
        self.fpn = FeaturePyramidNetwork()
        self.anchor_gen = AnchorGenerator()
        self.cls_head = ClassificationHead(num_classes=num_classes)
        self.reg_head = RegressionHead()
        self.postprocessor = PostProcessor(
            score_thresh=score_thresh,
            nms_thresh=nms_thresh,
            detections_per_img=detections_per_img,
        )

    def forward(self, images: torch.Tensor, targets: list = None):
        """
        Forward pass of RetinaNet.

        In training mode (self.training == True):
            Returns raw predictions and anchors for external loss computation.
        In evaluation mode (self.training == False):
            Returns a list of detection dictionaries per image.

        Args:
            images (Tensor):           Batch of images — [B, 3, H, W].
            targets (list[dict], optional): Ground-truth targets (unused in forward,
                                            provided for API consistency).

        Returns:
            Training mode:
                cls_preds (Tensor): [B, N, num_classes] — class logits.
                reg_preds (Tensor): [B, N, 4]           — box deltas.
                anchors   (Tensor): [N, 4]              — anchors in (x1,y1,x2,y2).

            Inference mode:
                List[dict]: One dict per image, each containing:
                    "boxes"  (Tensor): [K, 4] detected boxes in (x1,y1,x2,y2).
                    "scores" (Tensor): [K]    confidence scores.
                    "labels" (Tensor): [K]    class indices.
        """
        # ── 1. Backbone ──────────────────────────────────────────────────────
        c3, c4, c5 = self.backbone(images)

        # ── 2. Feature Pyramid Network ────────────────────────────────────────
        features = self.fpn(c3, c4, c5)  # [P3, P4, P5, P6, P7]

        # ── 3. Parallel prediction heads ─────────────────────────────────────
        cls_preds = self.cls_head(features)  # [B, N, C]
        reg_preds = self.reg_head(features)  # [B, N, 4]

        # ── 4. Anchor generation ──────────────────────────────────────────────
        feature_shapes = [f.shape[-2:] for f in features]  # list of (H, W)
        anchors_cxcywh = self.anchor_gen.generate_anchors(feature_shapes, images.device)

        # Convert anchors from centre format to corner format
        anchors_xyxy = self._cxcywh_to_xyxy(anchors_cxcywh)  # [N, 4]

        if self.training:
            return cls_preds, reg_preds, anchors_xyxy

        # ── 5. Post-processing (inference only) ───────────────────────────────
        return self.postprocessor(cls_preds, reg_preds, anchors_xyxy)

    @staticmethod
    def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
        """Convert boxes from (cx, cy, w, h) to (x1, y1, x2, y2)."""
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
