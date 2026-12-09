"""Plane rectification from one rectangle (core.plane)."""

import cv2 as cv
import numpy as np

from gui.sherloq_app.core import plane as P

W, H = 4000, 3000
F = 3600.0
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])


def _rot(yaw, pitch=0.0, roll=0.0):
    y, p, r = np.radians([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


R = _rot(40, -15, 5)
T = np.array([-0.5, -0.3, 4.0])
SIGN = np.array([[0, 0], [1.2, 0], [1.2, 0.8], [0, 0.8]])  # metres


def _project(pts, Rm=R, t=T):
    X = np.c_[np.asarray(pts, float), np.zeros(len(pts))]
    q = (K @ (Rm @ X.T + t[:, None])).T
    return q[:, :2] / q[:, 2:]


def _noisy(pts, seed, sd=0.7):
    return _project(pts) + np.random.default_rng(seed).normal(0, sd, (len(pts), 2))


def test_known_size_measurements():
    pl = P.Plane(_noisy(SIGN, 0), 1.2, 0.8, 2.0, None, (W, H))
    a, b = np.array([0.1, 0.1]), np.array([1.05, 0.7])
    ia, ib = _noisy(np.array([a, b]), 1)
    d = P.measure(pl, ia, ib)
    true = np.linalg.norm(a - b)
    assert abs(d.value - true) < 0.01 * true
    assert 0 < d.sd < 0.02 * true
    assert abs(d.value - true) < 4 * d.sd


def test_height_estimated_from_perspective():
    corners = _noisy(SIGN, 2)
    s = P.solve(P.Plane(corners, 1.2, None, 2.0, None, (W, H)))
    assert s.ok and s.estimated_height
    assert abs(s.height - 0.8) < 0.03
    assert abs(s.focal - F) < 0.1 * F
    assert s.height_sd is not None and s.height_sd < 0.03
    s = P.solve(P.Plane(corners, 1.2, None, 2.0, F, (W, H)))
    assert abs(s.height - 0.8) < 0.015


def test_counter_clockwise_clicks_are_not_mirrored():
    corners = _noisy(SIGN, 3)
    cw = P.solve(P.Plane(corners, 1.2, 0.8, 2.0, None, (W, H)))
    ccw = P.solve(P.Plane(corners[[1, 0, 3, 2]], 1.2, 0.8, 2.0, None, (W, H)))
    p = _project(np.array([[0.3, 0.2]]))
    a, b = cw.to_plane(p)[0], ccw.to_plane(p)[0]
    # starting top right and running left: the view turns by 180 degrees instead of mirroring
    assert np.allclose(a, [0.3, 0.2], atol=0.01)
    assert np.allclose(b, [0.9, 0.6], atol=0.01)


def test_pasted_box_with_wrong_perspective_is_flagged():
    pl = P.Plane(_noisy(SIGN, 4), 1.2, 0.8, 2.0, None, (W, H))
    box = np.array([[0.2, 0.2], [0.9, 0.2], [0.9, 0.45], [0.2, 0.45]])
    genuine = P.check_rectangle(pl, _noisy(box, 5))
    assert not genuine.flagged
    assert np.all(np.abs(genuine.angles - 90) < 3)
    # the same box drawn as if the plane were turned 12 degrees
    centre = box.mean(0)
    Rp = R @ _rot(12)
    pasted = _project(box - centre, Rp, R @ np.r_[centre, 0] + T)
    check = P.check_rectangle(pl, pasted + np.random.default_rng(6).normal(0, 0.7, (4, 2)))
    assert check.flagged
    assert "not a rectangle" in check.summary()


def test_rectified_view_restores_the_rectangle():
    img = np.full((H, W, 3), 90, np.uint8)
    board = np.zeros((800, 1200, 3), np.uint8)  # 1 mm per pixel, 100 mm squares
    for i in range(8):
        for j in range(12):
            if (i + j) % 2 == 0:
                board[i * 100 : (i + 1) * 100, j * 100 : (j + 1) * 100] = 255
    Hm = P.homography(np.array([[0, 0], [1200, 0], [1200, 800], [0, 800]], float), _project(SIGN))
    warped = cv.warpPerspective(board, Hm, (W, H))
    mask = cv.warpPerspective(np.full(board.shape[:2], 255, np.uint8), Hm, (W, H)) > 128
    img[mask] = warped[mask]
    s = P.solve(P.Plane(_project(SIGN), 1.2, 0.8, 2.0, None, (W, H)))
    r = P.rectify(img, s, margin=0.1)
    assert r is not None
    # sample square centres: alternating colour on a regular grid
    errors = 0
    for i in range(8):
        for j in range(12):
            x, y = r.to_output(np.array([(j + 0.5) * 0.1, (i + 0.5) * 0.1]))
            value = r.image[int(round(y)), int(round(x)), 0]
            errors += (value > 128) != ((i + j) % 2 == 0)
    assert errors == 0
    assert len(P.grid_lines(s)) > 10


def test_bad_outlines():
    bow_tie = np.array([[0, 0], [100, 100], [100, 0], [0, 100]], float) + 500
    s = P.solve(P.Plane(bow_tie, 1.0, 1.0, 2.0, None, (W, H)))
    assert not s.ok and "convex" in s.notes[0]
    # an axis aligned square seen straight on: no perspective, the aspect is unknown
    square = np.array([[1000, 1000], [1500, 1000], [1500, 1500], [1000, 1500]], float)
    s = P.solve(P.Plane(square, 1.0, None, 2.0, None, (W, H)))
    assert not s.ok
    assert P.measure(P.Plane(square, 1.0, None, 2.0, None, (W, H)), (1100, 1100), (1200, 1100)) is None
