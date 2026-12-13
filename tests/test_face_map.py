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


def test_detector_difs_crop_region_and_threshold_rejection():
    rng = np.random.default_rng(5)
    faces = rng.random((30, 24 * 22))
    model = fit_eigenfaces(standardize(faces), 10)
    detector = FaceMapDetector(
        model,
        (24, 22),
        difs_weight=2.0,
        rho=0.2,
        min_mean_corr=0.4,
        crop_region=(32, 96, 16, 76),
        threshold=1.0,
    )
    scores = detector.score_rows(standardize(faces))
    assert scores.shape == (30,) and np.all(scores >= 0)
    # A flat wall or smooth gradient must be rejected cleanly
    assert detector.detect(np.full((240, 320), 0.8)) is None
    assert detector.detect(rng.random((240, 320)) * 0.01 + 0.8) is None


def test_detector_mean_corr_tolerates_strong_side_lighting():
    rng = np.random.default_rng(6)
    h, w = 24, 22
    yy, xx = np.mgrid[0:h, 0:w]
    # Symmetric face-like template: dark eye row + dark mouth row on bright oval
    template = 0.7 - 0.35 * np.exp(-((yy - 7) ** 2) / 4.0) - 0.25 * np.exp(-((yy - 18) ** 2) / 3.0)
    faces = np.stack([
        np.clip(template + 0.05 * rng.normal(size=(h, w)), 0.0, 1.0) for _ in range(30)
    ]).reshape(30, -1)
    model = fit_eigenfaces(standardize(faces), 10)
    detector = FaceMapDetector(
        model, (h, w), face_heights=(h,), difs_weight=1.0, min_mean_corr=0.4, min_std=0.03
    )
    # Apply strong left-to-right side-lighting gradient onto the face inside a dark scene
    ramp = np.linspace(0.25, 1.25, w)[None, :]
    side_lit = np.clip(template * ramp, 0.0, 1.0)
    scene = np.full((60, 60), 0.1)
    scene[18:18 + h, 19:19 + w] = side_lit
    found = detector.detect(scene)
    assert found is not None
    (x, y, _, _), _ = found
    assert abs(x - 19) <= 2 and abs(y - 18) <= 2
    # A smooth horizontal wall gradient (high raw std, tiny non-ramp detail) must still be rejected
    wall_grad = np.tile(np.linspace(0.35, 0.85, 60), (60, 1))
    assert detector.detect(wall_grad) is None
