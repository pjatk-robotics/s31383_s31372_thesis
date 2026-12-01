import torch
from torch import nn
from torch.nn.functional import interpolate
from torchvision.models import resnet18, ResNet18_Weights


class ImagePreprocessor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 3, 1),
        )

        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images):
        features = self.encoder((images - self.mean) / self.std)
        residual = interpolate(self.decoder(features), size=images.shape[-2:], mode="bilinear", align_corners=False)
        return (images + residual).clamp(0, 1)
