import torch
import kornia
from torch.nn import (Module, Conv2d, ReLU,
                      Tanh, Sequential)


class BrightnessEnhancer(Module):
    def __init__(self):
        super().__init__()
        self.modifier = Sequential(
            Conv2d(1, 16, kernel_size=3, padding=1),
            ReLU(),
            Conv2d(16, 1, kernel_size=3, padding=1),
            Tanh()
        )

    def forward(self, x_rgb):
        x_hls = kornia.color.rgb_to_hls(x_rgb)

        h = x_hls[:, 0:1, :, :]
        l = x_hls[:, 1:2, :, :]
        s = x_hls[:, 2:3, :, :]

        l_delta = self.modifier(l)
        l_new = torch.clamp(l + l_delta, 0.0, 1.0)

        x_hls_new = torch.cat([h, l_new, s], dim=1)

        return kornia.color.hls_to_rgb(x_hls_new)