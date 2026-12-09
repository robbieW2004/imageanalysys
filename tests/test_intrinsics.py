"""Focal length and optical centre from vanishing points (core.intrinsics)."""

import numpy as np

from gui.sherloq_app.core import intrinsics as I
from gui.sherloq_app.core.geometry import Segment

W, H = 4000, 3000


def _rotation(yaw=35.0, pitch=-12.0, roll=2.0):
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def _scene(f, pp, width, height, noise=0.5, seed=0, sets=3, per_set=4):
    """Long edges along three perpendicular scene axes, seen by a pinhole
    camera with focal f and principal point pp, inside a width x height frame."""
    rng = np.random.default_rng(seed)
    K = np.array([[f, 0, pp[0]], [0, f, pp[1]], [0, 0, 1]])
    R = _rotation()
    dirs = []
    for k in range(sets):
        segs = []
        while len(segs) < per_set:
            X = np.array([rng.uniform(-5, 5), rng.uniform(-3, 3), rng.uniform(10, 18)])
            P = np.array([X, X + rng.uniform(2, 5) * (R @ np.eye(3)[k])])
            uv = (K @ P.T).T
            uv = uv[:, :2] / uv[:, 2:]
            inside = (uv[:, 0] > 0) & (uv[:, 0] < width) & (uv[:, 1] > 0) & (uv[:, 1] < height)
            if P[:, 2].min() < 1 or not inside.all() or np.linalg.norm(uv[1] - uv[0]) < 0.2 * min(width, height):
                continue
            uv = uv + rng.normal(0, noise, uv.shape)
            segs.append(Segment(tuple(uv[0]), tuple(uv[1]), 4 * noise))
        dirs.append(I.Direction(segs, "xyz"[k]))
    return dirs


def _f35(f, width, height):
    return f / np.hypot(width, height) * I.DIAG_35


def test_uncropped_photo_is_consistent():
    f = 3600.0
    centre = np.array([(W - 1) / 2, (H - 1) / 2])
    r = I.estimate(_scene(f, centre, W, H), W, H, f35=_f35(f, W, H))
    assert r.ok and r.free_centre
    assert abs(r.focal - f) < 0.05 * f
    assert r.centre_offset < 0.03
    assert not r.off_centre
    assert r.focal_verdict == "consistent"
    assert "Consistent with the EXIF" in r.summary()


def test_off_centre_crop_is_found():
    """Keep the top left 60% of the frame: the optical centre ends up in the
    bottom right corner, and the focal length is too long for the EXIF lens
    on the smaller frame."""
    f = 3000.0
    centre = np.array([(W - 1) / 2, (H - 1) / 2])
    w, h = int(0.6 * W), int(0.6 * H)
    r = I.estimate(_scene(f, centre, w, h, seed=1), w, h, f35=_f35(f, W, H))
    assert r.ok
    assert np.linalg.norm(r.principal - centre) < 0.05 * np.hypot(w, h)
    assert r.off_centre
    assert r.focal_verdict == "longer"
    assert abs(r.ratio - 1 / 0.6) < 0.15


def test_wider_than_the_lens_is_impossible():
    f = 3000.0
    centre = np.array([(W - 1) / 2, (H - 1) / 2])
    r = I.estimate(_scene(f, centre, W, H, seed=2), W, H, f35=_f35(1.5 * f, W, H))
    assert r.focal_verdict == "shorter"
    assert "does not fit this camera" in r.summary()


def test_two_directions_assume_the_centre():
    f = 3300.0
    centre = np.array([(W - 1) / 2, (H - 1) / 2])
    r = I.estimate(_scene(f, centre, W, H, seed=3, sets=2), W, H)
    assert r.ok and not r.free_centre
    assert abs(r.focal - f) < 0.06 * f
    assert r.centre_offset is None and not r.off_centre
    assert r.focal_verdict == ""
    assert len(r.pair_focals) == 1


def test_not_enough_lines_and_bad_directions():
    r = I.estimate([I.Direction([Segment((0, 0), (10, 10))])], W, H)
    assert not r.ok and "two or more segments" in r.summary()
    # two sets of lines converging on the same side, close together: their
    # directions cannot be perpendicular, so there is no real focal length
    a = I.Direction([Segment((100, 100), (900, 500)), Segment((100, 900), (900, 700))])
    b = I.Direction([Segment((100, 200), (900, 560)), Segment((100, 800), (900, 640))])
    r = I.estimate([a, b], W, H)
    assert not r.ok
