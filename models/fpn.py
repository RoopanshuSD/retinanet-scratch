"""
models/fpn.py

Feature Pyramid Network (FPN) for RetinaNet.

The FPN builds a top-down pathway with lateral connections to create a
rich, multi-scale feature hierarchy. RetinaNet uses five pyramid levels
{P3, P4, P5, P6, P7}, which correspond to effective strides of
{8, 16, 32, 64, 128} pixels in the input image.

Reference: Lin et al., "Feature Pyramid Networks for Object Detection", CVPR 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeaturePyramidNetwork(nn.Module):
    """
    Feature Pyramid Network (FPN) that fuses multi-scale backbone features
    into five pyramid levels for dense object detection.

    Architecture:
        Bottom-up path  : C3, C4, C5 from ResNet backbone
        Lateral convs   : 1×1 convolutions to project all inputs to `out_channels`
        Top-down path   : nearest-neighbour upsampling + lateral addition
        Smooth convs    : 3×3 convolutions applied after each fusion step
        Extra levels    : P6 from C5 via stride-2 conv; P7 from ReLU(P6) via stride-2 conv

    Args:
        in_channels (list[int]): Channels of [C3, C4, C5]. Default: [512, 1024, 2048].
        out_channels (int):      Output channels for every pyramid level. Default: 256.

    Output:
        List of five tensors [P3, P4, P5, P6, P7], each with `out_channels` channels.
        Strides: [8, 16, 32, 64, 128] (relative to the input image).
    """

    def __init__(self, in_channels: list = [512, 1024, 2048], out_channels: int = 256):
        super().__init__()

        # --- Lateral (1×1) projections ---
        self.lateral_c3 = nn.Conv2d(in_channels[0], out_channels, kernel_size=1)
        self.lateral_c4 = nn.Conv2d(in_channels[1], out_channels, kernel_size=1)
        self.lateral_c5 = nn.Conv2d(in_channels[2], out_channels, kernel_size=1)

        # --- Smooth (3×3) convolutions applied after top-down fusion ---
        self.smooth_p3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth_p4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.smooth_p5 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # --- Extra levels (not part of the top-down path) ---
        # P6: stride-2 conv on C5 directly (captures very large objects)
        self.p6_conv = nn.Conv2d(in_channels[2], out_channels, kernel_size=3, stride=2, padding=1)
        # P7: stride-2 conv on ReLU(P6) (coarsest pyramid level)
        self.p7_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

        self._init_weights()

    def _init_weights(self):
        """Kaiming-normal initialisation for all conv layers."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor):
        """
        Args:
            c3 (Tensor): Backbone feature map — [B, 512,  H/8,  W/8]
            c4 (Tensor): Backbone feature map — [B, 1024, H/16, W/16]
            c5 (Tensor): Backbone feature map — [B, 2048, H/32, W/32]

        Returns:
            List[Tensor]: [P3, P4, P5, P6, P7]
                P3 — [B, 256, H/8,   W/8]
                P4 — [B, 256, H/16,  W/16]
                P5 — [B, 256, H/32,  W/32]
                P6 — [B, 256, H/64,  W/64]
                P7 — [B, 256, H/128, W/128]
        """
        # Step 1: Lateral 1×1 projections (channel reduction)
        lat_c3 = self.lateral_c3(c3)  # [B, 256, H/8,  W/8]
        lat_c4 = self.lateral_c4(c4)  # [B, 256, H/16, W/16]
        lat_c5 = self.lateral_c5(c5)  # [B, 256, H/32, W/32]

        # Step 2: Top-down pathway (coarse → fine merging)
        p5 = lat_c5
        p4 = lat_c4 + F.interpolate(p5, scale_factor=2, mode="nearest")
        p3 = lat_c3 + F.interpolate(p4, scale_factor=2, mode="nearest")

        # Step 3: Smooth with 3×3 conv to reduce aliasing from upsampling
        p3 = self.smooth_p3(p3)
        p4 = self.smooth_p4(p4)
        p5 = self.smooth_p5(p5)

        # Step 4: Extra levels for very large objects
        p6 = self.p6_conv(c5)
        p7 = self.p7_conv(F.relu(p6))

        return [p3, p4, p5, p6, p7]
