import numpy as np

from gui.sherloq_app.core import distortion as LD

W, H = 4000, 3000
C = (W / 2, H / 2)
S = np.hypot(W, H) / 2


def _edge(a, b, k, rng, n=7, sd=1.0, shift=(0.0, 0.0)):
    t = np.linspace(0, 1, n)[:, None]
    p = np.asarray(a, float) + t * (np.asarray(b, float) - np.asarray(a, float))
    d = LD.distort(p + np.asarray(shift), k, C, S) - np.asarray(shift)
    return LD.Edge([tuple(q) for q in d + rng.normal(0, sd, d.shape)])


EDGES = [((200, 300), (200, 2700)), ((3800, 250), (3700, 2750)), ((300, 200), (3700, 220)), ((400, 2800), (3600, 2850)), ((600, 500), (1800, 2600))]


def test_distort_and_undistort_are_inverse():
    p = np.array([[10.0, 20.0], [3990.0, 2990.0], [2000.0, 1500.0]])
    for k in (-0.3, 0.0, 0.2):
        assert np.allclose(LD.undistort(LD.distort(p, k, C, S), k, C, S), p, atol=1e-6)


def test_coefficient_is_recovered_and_edges_agree():
    rng = np.random.default_rng(0)
    edges = [_edge(a, b, -0.15, rng) for a, b in EDGES]
    res = LD.check(edges, W, H)
    assert abs(res.k + 0.15) < 3 * res.sd + 0.005
    assert res.flagged == []
    assert "agree" in res.summary()


def test_edge_bent_for_another_place_is_flagged():
    rng = np.random.default_rng(1)
    edges = [_edge(a, b, -0.15, rng) for a, b in EDGES]
    # a pole from the far left of its own photo, pasted near the right side here
    edges.append(_edge((3300, 400), (3300, 2600), -0.15, rng, shift=(-2800, 0)))
    res = LD.check(edges, W, H)
    assert res.flagged == [5]


def test_too_few_points():
    res = LD.check([LD.Edge([(0, 0), (10, 10)])], W, H)
    assert not res.fits[0].ok
    assert "Mark at least one" in res.summary()


def test_centre_search_finds_an_off_centre_crop():
    rng = np.random.default_rng(2)
    true_c = (W / 2 + 500, H / 2 - 300)
    edges = []
    for a, b in EDGES:
        t = np.linspace(0, 1, 9)[:, None]
        p = np.asarray(a, float) + t * (np.asarray(b, float) - np.asarray(a, float))
        d = LD.distort(p, -0.2, true_c, S)
        edges.append(LD.Edge([tuple(q) for q in d + rng.normal(0, 0.5, d.shape)]))
    c = LD.search_centre(edges, W, H, steps=13)
    assert np.hypot(c[0] - true_c[0], c[1] - true_c[1]) < 400
