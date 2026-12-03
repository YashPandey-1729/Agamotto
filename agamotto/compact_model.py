"""Binary U-Net with a compact MobileNetV3-Large encoder and decoder."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from .model import DecoderBlock

COMPACT_ENCODER_WEIGHTS = MobileNet_V3_Large_Weights.IMAGENET1K_V2


class CompactRoadUNet(nn.Module):
    """Map normalized BCHW RGB to one road logit per input pixel."""

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = COMPACT_ENCODER_WEIGHTS if pretrained else None
        features = mobilenet_v3_large(weights=weights).features
        # Tap each spatial scale before the next downsampling block.
        self.stage1 = features[:2]     # 16 channels at 1/2
        self.stage2 = features[2:4]    # 24 channels at 1/4
        self.stage3 = features[4:7]    # 40 channels at 1/8
        self.stage4 = features[7:13]   # 112 channels at 1/16
        self.stage5 = features[13:16]  # 160 channels at 1/32

        self.decode4 = DecoderBlock(160 + 112, 96)
        self.decode3 = DecoderBlock(96 + 40, 48)
        self.decode2 = DecoderBlock(48 + 24, 24)
        self.decode1 = DecoderBlock(24 + 16, 16)

        # Learn four subpixel logits at half resolution to retain thin roads
        # without running a feature decoder block over the full-size tile.
        projection = nn.Conv2d(16, 4, kernel_size=3, padding=1)
        with torch.no_grad():
            # Start all subpixel offsets with the same projection.
            projection.weight.copy_(projection.weight[:1].clone().expand_as(projection.weight))
            projection.bias.zero_()
        self.head = nn.Sequential(projection, nn.PixelShuffle(2))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        e1 = self.stage1(image)
        e2 = self.stage2(e1)
        e3 = self.stage3(e2)
        e4 = self.stage4(e3)
        e5 = self.stage5(e4)

        x = self.decode4(e5, e4.shape[-2:], e4)
        x = self.decode3(x, e3.shape[-2:], e3)
        x = self.decode2(x, e2.shape[-2:], e2)
        x = self.decode1(x, e1.shape[-2:], e1)
        height, width = image.shape[-2:]
        return self.head(x)[..., :height, :width]
