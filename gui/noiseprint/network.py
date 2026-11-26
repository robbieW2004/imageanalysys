#
# Copyright (c) 2019 Image Processing Research Group of University Federico II of Naples ('GRIP-UNINA').
# All rights reserved.
# This work should only be used for nonprofit purposes.
#
# By downloading and/or using any of these files, you implicitly agree to all the
# terms of the license, as specified in the document LICENSE.txt
# (included in this package) and online at
# http://www.grip.unina.it/download/LICENSE_OPEN.txt
#
# PyTorch port of the original TensorFlow 1 FullConvNet (inference only).
# Batch normalization (moving statistics) is folded into the convolution
# weights when the original checkpoints are converted, so every level is a
# 3x3 convolution with bias, followed by ReLU except for the last level.

import numpy as np
import torch
from torch import nn

NUM_LEVELS = 17


class FullConvNet(nn.Module):
    """17 level fully convolutional Noiseprint extractor."""

    def __init__(self, num_levels: int = NUM_LEVELS) -> None:
        super().__init__()
        chans = [1] + [64] * (num_levels - 1) + [1]
        self.convs = nn.ModuleList(
            nn.Conv2d(chans[i], chans[i + 1], 3, padding=1, bias=True)
            for i in range(num_levels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = len(self.convs) - 1
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < last:
                x = torch.relu(x)
        return x

    @classmethod
    def from_npz(cls, path: str) -> "FullConvNet":
        """Load weights converted from the original checkpoints."""
        data = np.load(path)
        n = sum(1 for k in data.files if k.endswith("_w"))
        net = cls(n)
        with torch.no_grad():
            for i, conv in enumerate(net.convs):
                conv.weight.copy_(torch.from_numpy(data[f"level_{i}_w"]))
                conv.bias.copy_(torch.from_numpy(data[f"level_{i}_b"]))
        return net.eval()
