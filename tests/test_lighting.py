import numpy as np

from gui.sherloq_app.core import lighting as LT


def _scene(lights, shape=(400, 600), seed=0):
    """Matte spheres on a mid grey background, each lit from its own direction
    (angle in degrees, image plane, counterclockwise from the right)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    img = np.full(shape, 90.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    spheres = []
    for k, (angle, elevation) in enumerate(lights):
        cx, cy, r = 110 + 190 * k, 200, 70
        a, e = np.radians(angle), np.radians(elevation)
        light = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # x right, y up, z to the camera
        dx, dy = (xx - cx) / r, (cy - yy) / r
        inside = dx**2 + dy**2 < 1
        dz = np.sqrt(np.clip(1 - dx**2 - dy**2, 0, 1))
        shade = 160 * np.clip(dx * light[0] + dy * light[1] + dz * light[2], 0, None) + 40
        img[inside] = shade[inside]
        spheres.append((cx, cy, r))
    img = np.clip(img + rng.normal(0, 1.5, shape), 0, 255).astype(np.uint8)
    return np.stack([img] * 3, -1), spheres


def _outline(cx, cy, r, start, stop, n=9, reverse=False):
    t = np.radians(np.linspace(start, stop, n))
    pts = [(cx + r * np.cos(a), cy - r * np.sin(a)) for a in t]
    return pts[::-1] if reverse else pts


def test_light_direction_from_sphere_outline():
    for angle in (30, 135, -60):
        img, ((cx, cy, r),) = _scene([(angle, 20)], shape=(400, 250))
        # half the outline, centred on the light, drawn either way round
        for rev in (False, True):
            e = LT.estimate(img, LT.Contour(_outline(cx, cy, r, angle - 100, angle + 100, reverse=rev)))
            assert e.ok, e.note
            assert LT.angle_difference(e.angle, angle) < 6, (angle, e.angle)
            assert e.sigma < 10
        flipped = LT.estimate(img, LT.Contour(_outline(cx, cy, r, angle - 100, angle + 100), flip=True))
        assert not flipped.ok  # samples in the flat background: no shading


def test_object_lit_from_elsewhere_is_flagged():
    img, spheres = _scene([(40, 30), (45, 10), (160, 20)])
    est = [LT.estimate(img, LT.Contour(_outline(cx, cy, r, 0, 300, 12))) for cx, cy, r in spheres]
    assert all(e.ok for e in est)
    c = LT.consistency(est)
    assert c.outliers == [2]
    assert LT.angle_difference(c.reference, 42) < 8
    ok = LT.consistency(est[:2])
    assert ok.consistent


def test_short_or_straight_outline_is_unusable():
    img, ((cx, cy, r),) = _scene([(0, 0)], shape=(400, 250))
    assert not LT.estimate(img, LT.Contour([(10, 10)])).ok
    straight = LT.estimate(img, LT.Contour([(cx - 60, cy + 75), (cx + 60, cy + 75)]))
    assert not straight.ok
    narrow = LT.estimate(img, LT.Contour(_outline(cx, cy, r, -10, 10, 5)))
    assert not narrow.ok and "span" in narrow.note


def test_outline_traced_slightly_off_is_snapped_to_the_edge():
    img, ((cx, cy, r),) = _scene([(70, 25)], shape=(400, 250))
    for dr in (-3, 3):
        e = LT.estimate(img, LT.Contour(_outline(cx, cy, r + dr, -30, 170)))
        assert e.ok and LT.angle_difference(e.angle, 70) < 6, (dr, e.angle)
