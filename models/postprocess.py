"""
models/postprocess.py

Post-processing for RetinaNet inference.

Converts raw cls/reg predictions and anchors into final detections by:
    1. Decoding box deltas → absolute (x1, y1, x2, y2) boxes
    2. Applying a confidence-score threshold
    3. Running class-specific Non-Maximum Suppression (NMS)
    4. Limiting to the top-K detections per image
"""

import torch
import torchvision.ops as ops


class PostProcessor:
    """
    Decodes RetinaNet raw outputs into final bounding box predictions.

    The box encoding/decoding follows the standard RCNN convention:
        tx = (gx - ax) / aw,   ty = (gy - ay) / ah
        tw = log(gw / aw),     th = log(gh / ah)

    Args:
        score_thresh (float): Minimum confidence score to retain a detection. Default: 0.05.
        nms_thresh (float):   IoU threshold for Non-Maximum Suppression. Default: 0.5.
        detections_per_img (int): Maximum detections to return per image. Default: 100.
    """

    def __init__(
        self,
        score_thresh: float = 0.05,
        nms_thresh: float = 0.5,
        detections_per_img: int = 100,
    ):
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.detections_per_img = detections_per_img

    def decode_boxes(self, anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
        """
        Decode predicted box deltas relative to anchors.

        Args:
            anchors (Tensor): [N, 4] anchor boxes in corner format (x1, y1, x2, y2).
            deltas  (Tensor): [B, N, 4] box regression deltas (tx, ty, tw, th).

        Returns:
            Tensor: [B, N, 4] decoded boxes in corner format.
        """
        anchors = anchors.unsqueeze(0)  # [1, N, 4] for broadcasting
        ax = (anchors[..., 0] + anchors[..., 2]) / 2  # anchor centre x
        ay = (anchors[..., 1] + anchors[..., 3]) / 2  # anchor centre y
        aw = anchors[..., 2] - anchors[..., 0]        # anchor width
        ah = anchors[..., 3] - anchors[..., 1]        # anchor height

        tx, ty, tw, th = deltas[..., 0], deltas[..., 1], deltas[..., 2], deltas[..., 3]

        # Apply delta transformations
        cx = tx * aw + ax
        cy = ty * ah + ay
        w  = torch.exp(tw.clamp(max=4.0)) * aw  # clamp prevents exploding exp
        h  = torch.exp(th.clamp(max=4.0)) * ah

        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return torch.stack([x1, y1, x2, y2], dim=-1)  # [B, N, 4]

    def __call__(
        self,
        cls_preds: torch.Tensor,
        reg_preds: torch.Tensor,
        anchors: torch.Tensor,
    ) -> list:
        """
        Run full post-processing for a batch of images.

        Args:
            cls_preds (Tensor): [B, N, C] — class logits.
            reg_preds (Tensor): [B, N, 4] — box deltas.
            anchors   (Tensor): [N, 4]   — anchors in (x1, y1, x2, y2).

        Returns:
            List[dict]: One dict per image with keys:
                "boxes"  (Tensor | list): Detected box coordinates.
                "scores" (Tensor | list): Confidence scores.
                "labels" (Tensor | list): Class indices.
        """
        scores_all = torch.sigmoid(cls_preds)          # [B, N, C]
        boxes_all  = self.decode_boxes(anchors, reg_preds)  # [B, N, 4]

        results = []
        for scores_b, boxes_b in zip(scores_all, boxes_all):
            # scores_b: [N, C], boxes_b: [N, 4]
            max_scores, labels = scores_b.max(dim=1)  # [N]

            # Score-threshold filtering
            keep = max_scores > self.score_thresh
            if keep.sum() == 0:
                results.append({"boxes": [], "scores": [], "labels": []})
                continue

            boxes_b  = boxes_b[keep]
            scores_k = max_scores[keep]
            labels_k = labels[keep]

            # NMS — operate per class for proper multi-class suppression
            keep_idx = ops.batched_nms(boxes_b, scores_k, labels_k, self.nms_thresh)
            keep_idx = keep_idx[: self.detections_per_img]

            results.append({
                "boxes":  boxes_b[keep_idx],
                "scores": scores_k[keep_idx],
                "labels": labels_k[keep_idx],
            })

        return results
