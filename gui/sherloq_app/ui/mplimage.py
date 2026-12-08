"""Large images on matplotlib axes without handing matplotlib every pixel.

``Axes.imshow`` resamples the whole array on every draw, in float64 with a
few temporaries: about 4 GB and seconds per draw for a 48 MP map.
``LargeImage`` gives matplotlib only the visible region, reduced to the size
it is drawn at, and refreshes it when the view is zoomed or panned.
"""

from __future__ import annotations

import math

import cv2 as cv
import numpy as np


class LargeImage:
    """A 2D array on ``ax`` in the coordinates of its full pixel grid (as
    ``imshow`` places it), so clicks, the navigation toolbar and saved figures
    see the original pixels while matplotlib only gets a reduced crop.

    ``scale`` is the resolution kept above the axes' size on screen (2 keeps a
    figure saved at twice the screen DPI sharp); ``**kwargs`` go to imshow."""

    def __init__(self, ax, data, scale=2.0, **kwargs):
        self.ax, self.scale = ax, scale
        self.data = np.asarray(data)
        h, w = self.data.shape[:2]
        self.full = (-0.5, w - 0.5, h - 0.5, -0.5)  # left, right, bottom, top
        self.window = None
        self.artist = ax.imshow(self._reduce(self.data, 1024), extent=self.full, **kwargs)
        ax.set_xlim(self.full[0], self.full[1])
        ax.set_ylim(self.full[2], self.full[3])
        ax.set_autoscale_on(False)  # set_extent must not move the view
        ax.callbacks.connect("xlim_changed", self._changed)
        ax.callbacks.connect("ylim_changed", self._changed)
        ax.figure.canvas.mpl_connect("resize_event", self._changed)
        self.update()

    def set_data(self, data):
        """New pixels over the same extent (as AxesImage.set_data)."""
        self.data = np.asarray(data)
        self.window = None
        self.update()

    def _changed(self, _event):
        self.update()

    def _target(self):
        box = self.ax.get_window_extent()
        return max(int(box.width * self.scale), 64), max(int(box.height * self.scale), 64)

    @staticmethod
    def _reduce(a, width, height=None):
        height = width if height is None else height
        h, w = a.shape[:2]
        f = max(w / width, h / height, 1)
        if f <= 1:
            return a
        size = (max(1, round(w / f)), max(1, round(h / f)))
        if a.dtype == bool:
            a = a.astype(np.uint8)
        return cv.resize(a, size, interpolation=cv.INTER_AREA)

    def update(self):
        a = self.data
        h, w = a.shape[:2]
        if h == 0 or w == 0:
            return
        left, right, bottom, top = self.full
        sx, sy = (right - left) / w, (bottom - top) / h
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        c0 = min(max(math.floor((x0 - left) / sx), 0), w - 1)
        c1 = max(min(math.ceil((x1 - left) / sx), w), c0 + 1)
        r0 = min(max(math.floor((y0 - top) / sy), 0), h - 1)
        r1 = max(min(math.ceil((y1 - top) / sy), h), r0 + 1)
        tw, th = self._target()
        window = (r0, r1, c0, c1, tw, th)
        if window == self.window:
            return
        self.window = window
        self.artist.set_data(self._reduce(a[r0:r1, c0:c1], tw, th))
        self.artist.set_extent((left + c0 * sx, left + c1 * sx, top + r1 * sy, top + r0 * sy))
