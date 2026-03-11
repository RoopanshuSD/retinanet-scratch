"""
models/anchors.py

Anchor generator for RetinaNet.

RetinaNet uses a multi-scale anchoring scheme tied to the FPN pyramid levels.
At each spatial location in each pyramid level, A = 9 anchor boxes are generated
by combining 3 aspect ratios and 3 octave scales:

    Aspect ratios : [0.5, 1.0, 2.0]
    Octave scales : [2^0, 2^(1/3), 2^(2/3)]

Anchor base sizes are chosen to match the effective stride of each pyramid level:
    P3 (stride 8)   → base size 32
    P4 (stride 16)  → base size 64
    P5 (stride 32)  → base size 128
    P6 (stride 64)  → base size 256
    P7 (stride 128) → base size 512
"""

import math
import itertools
import torch


class AnchorGenerator:
    """
    Generates multi-scale anchor boxes for all FPN pyramid levels.

    Anchors are parameterised in centre format (cx, cy, w, h) and
    later converted to corner format (x1, y1, x2, y2) during
    model forward passes.

    Args:
        pyramid_levels (list[int]): FPN levels to generate anchors for. Default: [3,4,5,6,7].
        strides (list[int]):        Effective stride for each pyramid level. Default: [8,16,32,64,128].
        sizes (list[int]):          Base anchor size for each pyramid level. Default: [32,64,128,256,512].
        ratios (list[float]):       Anchor aspect ratios (height/width). Default: [0.5,1.0,2.0].
        scales (list[float]):       Octave scales applied to each base size. Default: [1, 2^(1/3), 2^(2/3)].
    """

    def __init__(
        self,
        pyramid_levels: list = [3, 4, 5, 6, 7],
        strides: list = [8, 16, 32, 64, 128],
        sizes: list = [32, 64, 128, 256, 512],
        ratios: list = [0.5, 1.0, 2.0],
        scales: list = [1.0, 2 ** (1 / 3), 2 ** (2 / 3)],
    ):
        self.pyramid_levels = pyramid_levels
        self.strides = strides
        self.sizes = sizes
        self.ratios = ratios
        self.scales = scales

    def _anchors_for_location(self, base_size: int) -> torch.Tensor:
        """
        Generate A anchor templates centred at (0, 0) for one pyramid level.

        Each anchor is parameterised as (cx=0, cy=0, w, h).

        Args:
            base_size (int): The nominal anchor size for this pyramid level.

        Returns:
            Tensor: [A, 4] anchors in centre format (cx, cy, w, h).
        """
        anchors = []
        for scale, ratio in itertools.product(self.scales, self.ratios):
            area = (base_size * scale) ** 2
            w = math.sqrt(area / ratio)
            h = w * ratio
            anchors.append([0.0, 0.0, w, h])
        return torch.tensor(anchors, dtype=torch.float32)  # [A, 4]

    def _grid_anchors(
        self,
        grid_size: tuple,
        stride: int,
        base_anchors: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Tile anchor templates across the entire feature map grid.

        Args:
            grid_size (tuple): (H, W) of the feature map.
            stride (int):      Spatial stride of this pyramid level.
            base_anchors (Tensor): [A, 4] anchor templates (cx, cy, w, h).
            device (torch.device): Target device.

        Returns:
            Tensor: [H*W*A, 4] anchors placed at each grid location.
        """
        feat_h, feat_w = grid_size

        # Generate grid of (cx, cy) shifts aligned to stride
        shift_x = torch.arange(0, feat_w * stride, step=stride, device=device, dtype=torch.float32)
        shift_y = torch.arange(0, feat_h * stride, step=stride, device=device, dtype=torch.float32)
        shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing="ij")
        shifts = torch.stack([shift_x, shift_y], dim=-1).reshape(-1, 2)  # [H*W, 2]

        # Expand to [H*W, 4] by appending zeros for w and h
        zeros = torch.zeros_like(shifts)
        shifts = torch.cat([shifts, zeros], dim=1)  # [H*W, 4]

        # Broadcast: each shift gets every anchor template
        anchors = base_anchors.to(device).unsqueeze(0) + shifts.unsqueeze(1)  # [H*W, A, 4]
        return anchors.reshape(-1, 4)  # [H*W*A, 4]

    def generate_anchors(
        self, feature_shapes: list, device: torch.device
    ) -> torch.Tensor:
        """
        Generate all anchors across every FPN level.

        Args:
            feature_shapes (list[tuple]): (H, W) for each FPN level [P3..P7].
            device (torch.device): Device to place tensors on.

        Returns:
            Tensor: [Total_anchors, 4] in centre format (cx, cy, w, h).
                    Total_anchors = Σ Hi*Wi*A across all levels.
        """
        all_anchors = []
        for shape, size, stride in zip(feature_shapes, self.sizes, self.strides):
            base_anchors = self._anchors_for_location(size)          # [A, 4]
            level_anchors = self._grid_anchors(shape, stride, base_anchors, device)
            all_anchors.append(level_anchors)
        return torch.cat(all_anchors, dim=0)  # [Total_anchors, 4]
