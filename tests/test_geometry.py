import numpy as np

from gui.sherloq_app.core import geometry as g

W, H = 800, 600


def _shadows(light, n=5, behind=False, seed=0, jitter=1.5):
    """Shadow/object pairs consistent with a projected light position."""
    rng = np.random.default_rng(seed)
    light = np.asarray(light, float)
    out = []
    for _ in range(n):
        s = rng.uniform([50, 300], [W - 50, H - 20])
        d = (light - s) / np.linalg.norm(light - s)
        # in front: object between shadow and light; behind: on the other side
        o = s + (-d if behind else d) * rng.uniform(60, 200) + rng.normal(0, jitter, 2)
        out.append(g.ShadowConstraint(tuple(s), tuple(o), tolerance=6))
    return out


def _inside(poly, p):
    """Point in convex polygon: same side of every edge."""
    n = len(poly)
    signs = []
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        signs.append(np.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])))
    signs = [s for s in signs if s != 0]
    return all(s == signs[0] for s in signs)


def test_clip_square():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    half = g.clip(sq, g.HalfPlane(np.array([1.0, 0.0]), 0.5))
    assert abs(g.polygon_area(half) - 0.5) < 1e-12
    assert len(g.clip(sq, g.HalfPlane(np.array([1.0, 0.0]), -1.0))) == 0


def test_light_in_front_is_consistent_and_located():
    light = (650, -400)
    res = g.check_shadows(_shadows(light), W, H)
    assert res.consistent and len(res.front) > 0
    assert _inside(res.front, light)


def test_light_behind_camera_is_consistent():
    light = (300, -900)
    res = g.check_shadows(_shadows(light, behind=True, seed=3), W, H)
    assert res.consistent and len(res.behind) > 0 and len(res.front) == 0
    assert _inside(res.behind, light)


def test_distant_sun_is_consistent():
    # nearly parallel shadows: projected light far outside the image
    res = g.check_shadows(_shadows((W / 2 + 15000, -12000), seed=5, jitter=0.5), W, H)
    assert res.consistent


def test_doctored_shadow_is_found():
    cs = _shadows((650, -400), n=5, seed=1)
    s = np.asarray(cs[2].shadow)
    cs[2] = g.ShadowConstraint(tuple(s), tuple(s + np.array([-150.0, -40.0])), tolerance=6)  # points away
    res = g.check_shadows(cs, W, H)
    assert not res.consistent
    assert res.suspects == [2]
    assert all(2 in pair for pair in res.conflicts) and res.conflicts


def _segments(vp, n=5, seed=0, jitter=0.3):
    rng = np.random.default_rng(seed)
    vp = np.asarray(vp, float)
    out = []
    for _ in range(n):
        a = rng.uniform([100, 200], [W - 100, H - 50])
        d = (vp - a) / np.linalg.norm(vp - a)
        b = a + d * rng.uniform(80, 200)
        out.append(g.Segment(tuple(a + rng.normal(0, jitter, 2)), tuple(b + rng.normal(0, jitter, 2)), 2.0))
    return out


def test_vanishing_point_recovered_and_consistent():
    vp = (420, -1500)
    res = g.check_vanishing(_segments(vp))
    assert res.enough and res.flagged == []
    est = res.vanishing_point[:2] / res.vanishing_point[2]
    assert np.hypot(*(est - vp)) < 0.05 * np.hypot(*vp)


def test_wrong_segment_is_flagged():
    segs = _segments((420, -1500), n=5, seed=2)
    a = np.asarray(segs[1].a)
    segs[1] = g.Segment(tuple(a), tuple(a + np.array([150.0, -60.0])), 2.0)
    res = g.check_vanishing(segs)
    assert res.flagged == [1]
    assert res.deviations[1][0] > 10


def test_parallel_lines_vanishing_at_infinity():
    segs = [g.Segment((100, 100 + 80 * i), (500, 140 + 80 * i), 1.0) for i in range(4)]
    res = g.check_vanishing(segs)
    assert res.flagged == [] and abs(res.vanishing_point[2]) < 1e-6


def test_two_segments_not_enough():
    res = g.check_vanishing(_segments((0, -900), n=2))
    assert not res.enough and res.flagged == []


def _mirror_scene(seed=0, fake=None):
    """Object points in front of a wall mirror and their mirror images, seen by
    a pinhole camera; fake: index of a reflection drawn for another mirror."""
    rng = np.random.default_rng(seed)
    K = np.array([[700.0, 0, W / 2], [0, 700.0, H / 2], [0, 0, 1]])
    n = np.array([0.35, 0.1, -0.93])  # mirror normal, facing the camera
    n /= np.linalg.norm(n)
    p0 = np.array([0.0, 0.0, 9.0])  # a point on the mirror

    def proj(X):
        q = K @ X
        return q[:2] / q[2]

    out = []
    for k in range(6):
        X = p0 + np.array([rng.uniform(-2, 2), rng.uniform(-1.5, 1.5), 0]) + n * rng.uniform(0.5, 2.5)
        X = X - n * ((X - p0) @ n) + n * abs((X - p0) @ n)  # keep in front of the mirror
        normal = n if k != fake else np.array([-0.5, 0.3, -0.81]) / np.linalg.norm([-0.5, 0.3, -0.81])
        Xr = X - 2 * ((X - p0) @ normal) * normal
        out.append(g.ShadowConstraint(tuple(proj(Xr)), tuple(proj(X) + rng.normal(0, 0.5, 2)), tolerance=4))
    return out


def test_reflections_share_the_mirror_normal_vanishing_point():
    ok = g.check_reflections(_mirror_scene(), W, H)
    assert ok.consistent
    bad = g.check_reflections(_mirror_scene(fake=2), W, H)
    assert not bad.consistent
    assert 2 in bad.suspects
