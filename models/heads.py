"""
models/heads.py

Prediction heads for RetinaNet: Classification Head and Box Regression Head.

Both heads share the same architecture: four 3×3 conv layers with ReLU,
followed by a final prediction conv. Weights are shared across all FPN levels,
which reduces parameters and improves generalization.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

import math
import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """
    Classification subnetwork that predicts object category scores.

    For each spatial location and each of the A anchor boxes, the head
    predicts K class probability scores (K = number of foreground classes).

    Architecture:
        4 × (Conv 3×3 → ReLU) → Conv 3×3 → sigmoid (applied at loss time)

    Bias Initialisation:
        The final layer bias is set to -log((1-π)/π), where π = 0.01.
        This ensures that at the start of training, the network predicts
        foreground with low probability (~1%), preventing the massive class
        imbalance from dominating early gradients. (RetinaNet paper §4)

    Args:
        in_channels (int): Number of input feature channels (FPN output). Default: 256.
        num_anchors (int): Number of anchors per spatial location. Default: 9.
        num_classes (int): Number of foreground object classes. Default: 80.

    Input:
        features (List[Tensor]): FPN feature maps [P3, ..., P7],
                                 each of shape [B, in_channels, H, W].
    Output:
        Tensor: Concatenated logits of shape [B, total_anchors, num_classes].
    """

    def __init__(self, in_channels: int = 256, num_anchors: int = 9, num_classes: int = 80):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors

        # Four shared 3×3 conv layers with ReLU
        layers = []
        for _ in range(4):
            layers.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        self.shared_convs = nn.Sequential(*layers)

        # Final prediction layer: outputs A * K values per pixel
        self.output_conv = nn.Conv2d(
            in_channels, num_anchors * num_classes, kernel_size=3, padding=1
        )

        self._init_weights()

    def _init_weights(self):
        """Initialise all convs with Gaussian weights and bias for focal loss stability."""
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)

        for module in self.shared_convs.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

        nn.init.normal_(self.output_conv.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.output_conv.bias, bias_value)

    def forward(self, features: list) -> torch.Tensor:
        """
        Args:
            features (List[Tensor]): FPN pyramid levels [P3, P4, P5, P6, P7].

        Returns:
            Tensor: [B, Σ(Hi*Wi*A), K] — concatenated class logits across all levels.
        """
        outputs = []
        for feat in features:
            # feat: [B, C, H, W]
            feat = self.shared_convs(feat)
            out = self.output_conv(feat)          # [B, A*K, H, W]
            B, _, H, W = out.shape
            out = out.permute(0, 2, 3, 1)         # [B, H, W, A*K]
            out = out.reshape(B, -1, self.num_classes)  # [B, H*W*A, K]
            outputs.append(out)
        return torch.cat(outputs, dim=1)  # [B, total_anchors, K]


class RegressionHead(nn.Module):
    """
    Box regression subnetwork that predicts anchor-relative offsets.

    For each spatial location and each anchor, the head predicts four
    box deltas (tx, ty, tw, th) that encode the transformation from
    the anchor box to the ground-truth box.

    Architecture:
        4 × (Conv 3×3 → ReLU) → Conv 3×3

    Args:
        in_channels (int): Number of input feature channels. Default: 256.
        num_anchors (int): Number of anchors per spatial location. Default: 9.

    Input:
        features (List[Tensor]): FPN feature maps, each [B, in_channels, H, W].

    Output:
        Tensor: Concatenated box deltas of shape [B, total_anchors, 4].
    """

    def __init__(self, in_channels: int = 256, num_anchors: int = 9):
        super().__init__()
        self.num_anchors = num_anchors

        layers = []
        for _ in range(4):
            layers.append(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        self.shared_convs = nn.Sequential(*layers)

        # Final prediction: A * 4 values per pixel (tx, ty, tw, th per anchor)
        self.output_conv = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, features: list) -> torch.Tensor:
        """
        Args:
            features (List[Tensor]): FPN pyramid levels [P3, P4, P5, P6, P7].

        Returns:
            Tensor: [B, Σ(Hi*Wi*A), 4] — concatenated box deltas across all levels.
        """
        outputs = []
        for feat in features:
            # feat: [B, C, H, W]
            feat = self.shared_convs(feat)
            out = self.output_conv(feat)   # [B, A*4, H, W]
            B, _, H, W = out.shape
            out = out.permute(0, 2, 3, 1) # [B, H, W, A*4]
            out = out.reshape(B, -1, 4)   # [B, H*W*A, 4]
            outputs.append(out)
        return torch.cat(outputs, dim=1)  # [B, total_anchors, 4]
