import numpy as np

from gui.sherloq_app.core import eyes as E


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _eye(centre, light, gaze=(0, 0, 1), scale=4.0, n=12, noise=0.0, seed=0):
    """Clicked limbus points and highlight of a synthetic eye (image y down)."""
    rng = np.random.default_rng(seed)
    g = _unit(gaze)
    limbus = np.array([centre[0], -centre[1], 0.0])
    c = limbus - g * np.sqrt(E.CORNEA_MM**2 - E.LIMBUS_MM**2) * scale
    nrm = _unit(_unit(light) + [0, 0, 1])
    h = c + nrm * E.CORNEA_MM * scale
    u = _unit(np.cross(g, [0, 1, 0]) if abs(g[1]) < 0.9 else np.cross(g, [1, 0, 0]))
    w = np.cross(g, u)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = limbus + E.LIMBUS_MM * scale * (np.outer(np.cos(t), u) + np.outer(np.sin(t), w))
    pts = [(p[0] + rng.normal(0, noise), -p[1] + rng.normal(0, noise)) for p in ring]
    return E.Eye(pts, (h[0] + rng.normal(0, noise), -h[1] + rng.normal(0, noise)))


def test_frontal_eye_gives_the_light():
    for light in ([1, 1, 2], [-1, 0.3, 1], [0.2, -0.5, 1.5]):
        est = E.estimate(_eye((100, 80), light))
        assert est.ok and len(est.candidates) == 1
        assert E.angle_between(est.candidates[0], _unit(light)) < 1.0


def test_tilted_eye_has_the_light_among_two_candidates():
    light = _unit([0.6, 0.5, 1])
    est = E.estimate(_eye((200, 150), light, gaze=(0.6, 0.2, 1)))
    assert est.ok and len(est.candidates) == 2
    assert min(E.angle_between(c, light) for c in est.candidates) < 2.0


def test_eye_lit_from_elsewhere_is_flagged():
    light = [0.8, 0.6, 1.2]
    eyes = [
        _eye((100, 100), light, noise=0.3, seed=1),
        _eye((160, 100), light, noise=0.3, seed=2),
        _eye((400, 120), light, gaze=(0.1, 0.05, 1), noise=0.3, seed=3),
        _eye((470, 120), [-0.9, 0.4, 1.0], noise=0.3, seed=4),  # pasted face
    ]
    check = E.consistency([E.estimate(e) for e in eyes])
    assert check.outliers == [3]
    assert E.angle_between(check.reference, _unit(light)) < 6


def test_incomplete_marks():
    assert not E.estimate(E.Eye([(0, 0), (1, 1)])).ok
    eye = _eye((50, 50), [0, 0, 1])
    assert "highlight" in E.estimate(E.Eye(eye.limbus)).note
    far = E.Eye(eye.limbus, (500, 500))
    assert not E.estimate(far).ok
    circle = E.fit_limbus([(10, 0), (0, 10), (-10, 0)])
    assert abs(circle.a - 10) < 1e-6 and abs(circle.centre[0]) < 1e-6
