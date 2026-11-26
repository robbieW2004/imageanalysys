import numpy as np

from gui.sherloq_app.core import prnu_cluster as pc
from tests.test_prnu import _camera, _shot


def _collection():
    """3 cameras x 4 shots, 1 rotated shot of camera A, 2 one off cameras,
    1 image with another resolution, 1 unreadable entry."""
    rng = np.random.default_rng(42)
    items, truth = [], []
    for cam, seed in (("A", 10), ("B", 20), ("C", 30)):
        k = _camera(seed)
        for _ in range(4):
            items.append(_shot(rng, k))
            truth.append(cam)
    items.append(np.rot90(_shot(rng, _camera(10)), 1))
    truth.append("A")
    for seed in (40, 50):
        items.append(_shot(rng, _camera(seed)))
        truth.append(f"single{seed}")
    items.append(_shot(rng, _camera(10, shape=(200, 300))))
    truth.append("other_size")
    items.append(None)
    truth.append("broken")
    return items, truth


def _loader(items):
    def load(i):
        if items[i] is None:
            raise IOError("cannot read")
        return items[i]

    return load


def test_recovers_cameras_without_labels():
    items, truth = _collection()
    res = pc.cluster_images(_loader(items), len(items), crop=256)
    groups = [sorted(truth[i] for i in g) for g in res.clusters]
    assert groups[0] == ["A"] * 5  # includes the rotated shot
    assert sorted(map(tuple, groups[1:3])) == [("B",) * 4, ("C",) * 4]
    assert all(len(g) == 1 for g in groups[3:])
    assert len(groups) == 3 + 2 + 1  # 3 cameras, 2 singles, other size
    assert res.labels[-1] == -1 and len(res.errors) == 1
    mean, low = res.cluster_stats(res.clusters[0])
    assert low > 60 and mean >= low


def test_different_resolution_never_linked():
    items, truth = _collection()
    res = pc.cluster_images(_loader(items), len(items), crop=256)
    odd = truth.index("other_size")
    assert (res.similarity[odd, : odd] == pc.INCOMPARABLE).all()


def test_average_linkage_resists_single_spurious_link():
    # two tight groups joined by one spurious cross score well above threshold;
    # single linkage would chain them, average linkage (300/9 = 33 < 60) must not
    s = np.full((6, 6), 0.0)
    for g in ([0, 1, 2], [3, 4, 5]):
        for a in g:
            for b in g:
                s[a, b] = 500.0
    s[2, 3] = s[3, 2] = 300.0
    groups = pc.average_linkage(s, 60.0)
    assert sorted(map(tuple, groups)) == [(0, 1, 2), (3, 4, 5)]


def test_cancel_returns_none():
    items, _ = _collection()
    assert pc.cluster_images(_loader(items), len(items), crop=256, cancelled=lambda: True) is None
