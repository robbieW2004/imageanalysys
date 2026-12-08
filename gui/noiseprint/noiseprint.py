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
"""
@author: davide.cozzolino
"""

import os.path
from functools import lru_cache

import numpy as np
import torch

from .network import FullConvNet

slide = 1024  # 3072
largeLimit = 1050000  # 9437184
overlap = 34

weights_file = os.path.join(os.path.dirname(__file__), "nets", "%s_jpg%d.npz")

# Models exist for JPEG quality 51..100, plus 101 for uncompressed images.
MIN_QF, MAX_QF = 51, 101


@lru_cache(maxsize=1)
def _device() -> torch.device:
    """A CUDA or Apple GPU when PyTorch was built with one, else the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@lru_cache(maxsize=4)
def _load_net(model_name: str, qf: int) -> FullConvNet:
    # channels last lets oneDNN pick its fast convolution kernels on the CPU:
    # about twice as fast, same output to float rounding
    net = FullConvNet.from_npz(weights_file % (model_name, qf))
    return net.to(_device(), memory_format=torch.channels_last)


def _run(net: FullConvNet, img: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None]
        x = x.to(_device()).contiguous(memory_format=torch.channels_last)
        return net(x)[0, 0].float().cpu().numpy()


def genNoiseprint(img, QF=101, model_name="net"):
    """Noiseprint of a gray float image in [0, 1], same shape as the input.

    QF above 100 selects the model for uncompressed images; QF below 51 uses
    the lowest quality model available.
    """
    QF = int(min(max(QF, MIN_QF), MAX_QF))
    net = _load_net(model_name, QF)

    if img.shape[0] * img.shape[1] > largeLimit:
        # for large image the network is executed windows with partial overlapping
        res = np.zeros((img.shape[0], img.shape[1]), np.float32)
        for index0 in range(0, img.shape[0], slide):
            index0start = index0 - overlap
            index0end = index0 + slide + overlap

            for index1 in range(0, img.shape[1], slide):
                index1start = index1 - overlap
                index1end = index1 + slide + overlap
                clip = img[
                    max(index0start, 0) : min(index0end, img.shape[0]),
                    max(index1start, 0) : min(index1end, img.shape[1]),
                ]
                resB = _run(net, clip)

                if index0 > 0:
                    resB = resB[overlap:, :]
                if index1 > 0:
                    resB = resB[:, overlap:]
                resB = resB[: min(slide, resB.shape[0]), : min(slide, resB.shape[1])]

                res[
                    index0 : min(index0 + slide, res.shape[0]),
                    index1 : min(index1 + slide, res.shape[1]),
                ] = resB
    else:
        res = _run(net, img)
    return res
