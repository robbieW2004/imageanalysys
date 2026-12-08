import numpy as np
import pytest

pytest.importorskip("matplotlib")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from gui.sherloq_app.ui.mplimage import LargeImage


def _view(data, **kwargs):
    fig = Figure(figsize=(4, 3), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    return ax, LargeImage(ax, data, **kwargs)


def test_large_image_is_reduced_but_keeps_pixel_coordinates():
    data = np.random.default_rng(0).random((3000, 4000), np.float32)
    ax, view = _view(data, cmap="gray", vmin=0, vmax=1)
    shown = view.artist.get_array()
    assert max(shown.shape) <= 1000 < max(data.shape)
    assert view.artist.get_extent() == [-0.5, 3999.5, 2999.5, -0.5]
    assert ax.get_xlim() == (-0.5, 3999.5) and ax.get_ylim() == (2999.5, -0.5)


def test_zoom_shows_original_pixels_of_the_visible_region():
    data = np.arange(3000 * 4000, dtype=np.float32).reshape(3000, 4000)
    ax, view = _view(data)
    ax.set_xlim(99.5, 199.5)
    ax.set_ylim(249.5, 49.5)
    np.testing.assert_array_equal(view.artist.get_array(), data[50:250, 100:200])
    assert view.artist.get_extent() == [99.5, 199.5, 249.5, 49.5]


def test_set_data_keeps_the_extent_and_small_images_are_untouched():
    data = np.zeros((20, 30))
    ax, view = _view(data)
    np.testing.assert_array_equal(view.artist.get_array(), data)
    view.set_data(np.ones((18, 28)))
    assert view.artist.get_array().shape == (18, 28)
    assert view.artist.get_extent() == [-0.5, 29.5, 19.5, -0.5]
