import numpy as np

from gui.sherloq_app.core import heights as H


def _camera(tilt_deg=12.0, height=1.6, f=1000.0, size=(1200, 800), roll_deg=0.0):
    """Pinhole camera at (0, 0, height) looking along +y (world z up), pitched down and rolled."""
    w, h = size
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    t, r = np.radians(tilt_deg), np.radians(roll_deg)
    # world (x right, y forward, z up) to camera (x right, y down, z forward)
    base = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    pitch = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    roll = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    rot = roll @ pitch @ base
    centre = np.array([0, 0, height])

    def project(p):
        c = rot @ (np.asarray(p, float) - centre)
        q = k @ c
        return (q[0] / q[2], q[1] / q[2])

    return project


def _scene(project):
    horizon = (project((-1000, 5000, 1.6)), project((1000, 5000, 1.6)))
    verticals = [(project((x, y, 0)), project((x, y, 3))) for x, y in ((-4, 9), (5, 12), (0, 20))]
    return H.Scene(horizon, verticals, tolerance=1.0)


def test_heights_match_the_scene():
    for roll in (0.0, 4.0):
        project = _camera(roll_deg=roll)
        scene = _scene(project)
        people = [(-2, 6, 1.75), (1.5, 9, 1.62), (3, 14, 1.85), (-1, 20, 1.70)]
        items = [H.Measure(project((x, y, 0)), project((x, y, z))) for x, y, z in people]
        res = H.measure(scene, items)
        for r, (_, _, z) in zip(res, people):
            assert r.valid
            assert abs(r.relative - z / 1.6) < 0.02, (roll, r.relative, z / 1.6)
        res = H.measure(scene, items, reference=0, reference_height=1.75)
        for r, (_, _, z) in zip(res, people):
            assert abs(r.height - z) < 0.03 and r.height_sd < 0.08
        assert H.outliers(res, 1.5, 2.05) == []


def test_person_pasted_at_the_wrong_scale_is_flagged():
    project = _camera()
    scene = _scene(project)
    items = [H.Measure(project((x, y, 0)), project((x, y, z))) for x, y, z in ((-2, 6, 1.75), (2, 10, 1.68), (0, 15, 1.80))]
    # a person 1.75 m tall pasted at (3, 8) but scaled up 35% in the image
    b = np.array(project((3, 8, 0)))
    t = np.array(project((3, 8, 1.75)))
    items.append(H.Measure(tuple(b), tuple(b + 1.35 * (t - b))))
    res = H.measure(scene, items, reference=0, reference_height=1.75)
    assert res[3].height > 2.2
    assert H.outliers(res, 1.5, 2.05) == [3]


def test_swapped_points_and_level_camera_default():
    project = _camera(tilt_deg=0.0)
    scene = H.Scene((project((-1000, 5000, 1.6)), project((1000, 5000, 1.6))), [], tolerance=1.0)
    good = H.Measure(project((0, 8, 0)), project((0, 8, 0.8)))
    res = H.measure(scene, [good, H.Measure(good.top, good.base)])
    assert res[0].valid and abs(res[0].relative - 0.5) < 0.02
    assert not res[1].valid and res[1].note
    assert H.measure(scene, []) == []
