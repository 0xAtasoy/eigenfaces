"""Our detector with an eigenspace of the room: faces are told apart from the background."""

import numpy as np

from eigenfaces.align import standardize
from eigenfaces.eigenfaces import fit_eigenfaces
from eigenfaces.face_map import FaceMapDetector, box_iou, room_windows

WINDOW = (28, 23)


def _smooth(rng, n, size=WINDOW):
    """Random smooth images: like furniture, easy to rebuild from a few eigenvectors."""
    y, x = np.mgrid[0:1:size[0] * 1j, 0:1:size[1] * 1j]
    a = rng.normal(size=(n, 3, 1, 1))
    image = a[:, 0] * x + a[:, 1] * y + a[:, 2] * np.sin(6 * x)
    return 0.5 + 0.1 * image


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert box_iou((0, 0, 10, 10), (20, 0, 10, 10)) == 0
    assert np.isclose(box_iou((0, 0, 10, 10), (5, 0, 10, 10)), 1 / 3)


def test_room_windows_are_standardised_and_avoid_the_face():
    rng = np.random.default_rng(0)
    frame = rng.random((480, 640)) * 0.5
    face = (200.0, 100.0, 230.0, 280.0)
    frame[100:380, 200:430] += 10                           # a window on the face is very bright
    windows = room_windows(frame, face, WINDOW, rng, face_heights=(280,), per_height=200)
    assert windows.shape[1] == 28 * 23 and 0 < len(windows) < 200
    assert np.allclose(windows.mean(axis=1), 0) and np.allclose(windows.std(axis=1), 1)


def test_room_space_finds_the_face_and_rejects_an_empty_room():
    rng = np.random.default_rng(1)
    base = rng.random(WINDOW)                                # what all "faces" share
    faces = np.stack([base + 0.6 * rng.random(WINDOW) for _ in range(40)]).reshape(40, -1)
    room = _smooth(rng, 200).reshape(200, -1)
    model = fit_eigenfaces(standardize(faces), 5)
    room_model = fit_eigenfaces(standardize(room), 3)
    empty = _smooth(rng, 1, (120, 160))[0]
    scene = empty.copy()
    scene[40:68, 90:113] = (base + 0.6 * rng.random(WINDOW)) / 1.6
    detector = FaceMapDetector(model, WINDOW, face_heights=(28,), room=room_model)
    detector.calibrate(standardize(faces), standardize(room))
    (x, y, _, _), score = detector.detect(scene)
    assert abs(x - 90) <= 1 and abs(y - 40) <= 1 and score < detector.threshold
    assert detector.detect(empty) is None


def test_prior_without_a_good_window_is_ignored():
    rng = np.random.default_rng(2)
    faces = rng.random((30, 28 * 23))
    model = fit_eigenfaces(standardize(faces), 10)
    frame = rng.random((100, 160)) * 0.3
    frame[60:88, 120:143] = faces[0].reshape(WINDOW)
    prior = np.zeros_like(frame)
    prior[:50, :60] = 1.0                                    # something else moves
    best = FaceMapDetector(model, WINDOW, face_heights=(28,)).scan(frame)[1]
    detector = FaceMapDetector(model, WINDOW, face_heights=(28,), threshold=best + 1)
    (x, y, _, _), _ = detector.detect(frame, prior)
    assert (round(x), round(y)) == (120, 60)
