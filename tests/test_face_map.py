import numpy as np

from eigenfaces.align import standardize
from eigenfaces.eigenfaces import fit_eigenfaces
from eigenfaces.face_map import (
    FaceMapDetector,
    best_location,
    face_map_brute,
    face_map_fast,
    face_map_normalized,
    face_map_normalized_brute,
    face_map_printed,
)

WINDOW = (6, 5)


def _setup():
    rng = np.random.default_rng(0)
    return rng.random((20, 30)), rng.random((17, 14))


def test_corrected_equation_15_equals_direct_computation():
    faces, scene = _setup()
    model = fit_eigenfaces(faces, 6)
    assert np.allclose(face_map_fast(scene, model, WINDOW), face_map_brute(scene, model, WINDOW))


def test_printed_equation_15_is_wrong():
    faces, scene = _setup()
    model = fit_eigenfaces(faces, 6)
    assert not np.allclose(face_map_printed(scene, model, WINDOW),
                           face_map_brute(scene, model, WINDOW))


def test_normalised_face_map_equals_standardising_each_window():
    faces, scene = _setup()
    model = fit_eigenfaces(standardize(faces), 6)
    rows, cols = np.mgrid[0:12, 0:10]
    positions = np.stack([rows.ravel(), cols.ravel()], axis=1)
    fast = face_map_normalized(scene, model, WINDOW)
    assert np.allclose(fast.ravel(), face_map_normalized_brute(scene, model, WINDOW, positions))


def test_planted_face_is_found():
    faces, scene = _setup()
    model = fit_eigenfaces(faces)
    scene[4:10, 7:12] = faces[3].reshape(WINDOW)
    assert best_location(face_map_fast(scene, model, WINDOW)) == (4, 7)


def test_multiscale_detector_finds_enlarged_face():
    import cv2

    rng = np.random.default_rng(1)
    faces = rng.random((30, 28 * 23))
    model = fit_eigenfaces(standardize(faces), 10)
    frame = rng.random((240, 320)) * 0.3
    big = cv2.resize(faces[0].reshape(28, 23).astype(np.float32), (23 * 4, 28 * 4),
                     interpolation=cv2.INTER_NEAREST)
    frame[50:50 + 112, 100:100 + 92] = big
    detector = FaceMapDetector(model, (28, 23), face_heights=(112,))
    (x, y, w, h), eps = detector.detect(frame)
    assert abs(x - 100) <= 8 and abs(y - 50) <= 8 and abs(h - 112) < 1


def test_prior_restricts_the_search_and_is_ignored_if_empty():
    rng = np.random.default_rng(3)
    faces = rng.random((30, 28 * 23))
    model = fit_eigenfaces(standardize(faces), 10)
    frame = rng.random((120, 160))
    detector = FaceMapDetector(model, (28, 23), face_heights=(28,))
    prior = np.zeros_like(frame)
    prior[60:100, 100:140] = 1.0
    (x, y, w, h), _ = detector.detect(frame, prior)
    assert 90 <= x + w / 2 <= 150 and 50 <= y + h / 2 <= 110
    assert detector.detect(frame, np.zeros_like(frame)) is not None     # empty prior ignored


def test_tracking_searches_only_near_the_previous_box():
    rng = np.random.default_rng(4)
    faces = rng.random((30, 28 * 23))
    model = fit_eigenfaces(standardize(faces), 10)
    frame = rng.random((120, 200)) * 0.2
    frame[10:38, 10:33] = faces[0].reshape(28, 23)          # face 1, far left
    frame[60:88, 150:173] = faces[1].reshape(28, 23)        # face 2, far right
    detector = FaceMapDetector(model, (28, 23), face_heights=(28,))
    (x, y, w, h), _ = detector.detect(frame, near=(148.0, 58.0, 23.0, 28.0))
    assert abs(x - 150) <= 3 and abs(y - 60) <= 3
