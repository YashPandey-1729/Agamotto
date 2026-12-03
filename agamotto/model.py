"""Full-resolution binary U-Net models with ImageNet encoders."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

BASELINE_ARCHITECTURE = "unet_resnet18"
COMPACT_ARCHITECTURE = "unet_mobilenet_v3_large"
ENCODER_WEIGHTS = {
    BASELINE_ARCHITECTURE: "IMAGENET1K_V1",
    COMPACT_ARCHITECTURE: "IMAGENET1K_V2",
}


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, size: tuple[int, int], skip=None) -> torch.Tensor:
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat((x, skip), dim=1)
        return self.convs(x)


class RoadUNet(nn.Module):
    """Accept ImageNet-normalized BCHW RGB; return B1HW logits, without sigmoid.

    Training downloads the published ImageNet weights on first use. Set
    pretrained=False only for tests or when loading a saved state_dict offline.
    """

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        encoder = resnet18(weights=weights)
        self.stem = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu)
        self.pool = encoder.maxpool
        self.layer1 = encoder.layer1
        self.layer2 = encoder.layer2
        self.layer3 = encoder.layer3
        self.layer4 = encoder.layer4
        self.decode4 = DecoderBlock(512 + 256, 256)
        self.decode3 = DecoderBlock(256 + 128, 128)
        self.decode2 = DecoderBlock(128 + 64, 64)
        self.decode1 = DecoderBlock(64 + 64, 32)
        self.decode0 = DecoderBlock(32, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        e1 = self.stem(image)
        e2 = self.layer1(self.pool(e1))
        e3 = self.layer2(e2)
        e4 = self.layer3(e3)
        e5 = self.layer4(e4)
        x = self.decode4(e5, e4.shape[-2:], e4)
        x = self.decode3(x, e3.shape[-2:], e3)
        x = self.decode2(x, e2.shape[-2:], e2)
        x = self.decode1(x, e1.shape[-2:], e1)
        x = self.decode0(x, image.shape[-2:])
        return self.head(x)


def build_model(architecture: str, *, pretrained: bool = True) -> nn.Module:
    """Construct the training or offline inference architecture named by a checkpoint."""
    if architecture == BASELINE_ARCHITECTURE:
        return RoadUNet(pretrained=pretrained)
    if architecture == COMPACT_ARCHITECTURE:
        from .compact_model import CompactRoadUNet

        return CompactRoadUNet(pretrained=pretrained)
    raise ValueError(f"Unknown architecture {architecture!r}. Choose from {tuple(ENCODER_WEIGHTS)}.")
