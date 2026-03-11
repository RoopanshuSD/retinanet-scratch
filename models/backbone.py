"""
models/backbone.py

ResNet-50 backbone for RetinaNet.

The backbone extracts multi-scale feature maps {C3, C4, C5} from the input image.
These feature maps are then passed to the Feature Pyramid Network (FPN).

Feature map scales:
    C3 -> stride 8  (1/8 of input)
    C4 -> stride 16 (1/16 of input)
    C5 -> stride 32 (1/32 of input)
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class ResNetBackbone(nn.Module):
    """
    ResNet-50 backbone that extracts multi-scale feature maps for RetinaNet.

    The backbone uses the first four residual stages of ResNet-50. C2 features
    (stride 4) are discarded as they are too large and memory-intensive for
    dense prediction. C3, C4, and C5 are forwarded to the FPN.

    Args:
        pretrained (bool): If True, loads ImageNet-pretrained weights.
                           Strongly recommended for faster convergence.

    Output channels:
        C3: 512  (from layer2)
        C4: 1024 (from layer3)
        C5: 2048 (from layer4)
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet50(weights=weights)

        # Stem: conv1 → bn1 → relu → maxpool → stride 4
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )

        # Stage 1 (C2): output stride 4 — not used in RetinaNet
        self.layer1 = resnet.layer1

        # Stage 2 (C3): output stride 8  — 512 channels
        self.layer2 = resnet.layer2

        # Stage 3 (C4): output stride 16 — 1024 channels
        self.layer3 = resnet.layer3

        # Stage 4 (C5): output stride 32 — 2048 channels
        self.layer4 = resnet.layer4

    def forward(self, x: torch.Tensor):
        """
        Args:
            x (Tensor): Input image batch of shape [B, 3, H, W].

        Returns:
            Tuple[Tensor, Tensor, Tensor]:
                c3 — [B, 512,  H/8,  W/8]
                c4 — [B, 1024, H/16, W/16]
                c5 — [B, 2048, H/32, W/32]
        """
        x = self.stem(x)
        x = self.layer1(x)   # C2 — stride 4 (not used downstream)
        c3 = self.layer2(x)  # C3 — stride 8
        c4 = self.layer3(c3) # C4 — stride 16
        c5 = self.layer4(c4) # C5 — stride 32
        return c3, c4, c5
