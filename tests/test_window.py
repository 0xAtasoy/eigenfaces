"""The paper's Gaussian window (eliminating the background) and the demo's "no face" output."""

import subprocess
import sys

import cv2
import numpy as np
import pytest

from eigenfaces import config
from eigenfaces.demo import build_face_map_detector, build_recognizer, frame_line
from eigenfaces.recognition import (
    NOT_A_FACE,
    EigenfaceRecognizer,
    Prediction,
    gaussian_window,
)


def test_gaussian_window_is_centred_symmetric_and_scales():
    w = gaussian_window()
    assert w.shape == config.CROP_SHAPE and 0 < w.min() < w.max() <= 1
    assert np.allclose(w, w[::-1]) and np.allclose(w, w[:, ::-1])
    # log of a Gaussian is a parabola: second difference = -1 / sigma²
    assert np.allclose(np.diff(np.log(w[:, 45]), 2), -1 / 40**2)
    assert np.allclose(np.diff(np.log(w[55, :]), 2), -1 / 30**2)
    half = gaussian_window((56, 46))                      # sigma scales with the crop size
    assert np.allclose(np.diff(np.log(half[:, 22]), 2), -1 / 20**2)


def test_window_raw_multiplication_and_weighted_standardization():
    rng = np.random.default_rng(0)
    X, y = rng.random((30, 112, 92)), np.repeat(np.arange(6), 5)
    w = gaussian_window()
    # Without standardisation, window=w equals multiplying images by w first
    with_window = EigenfaceRecognizer(10, standardize=False, window=w).fit(X, y)
    by_hand = EigenfaceRecognizer(10, standardize=False).fit(X * w, y)
    queries = rng.random((5, 112, 92))
    assert np.allclose(with_window.match(queries)[1], by_hand.match(queries * w)[1])
    # With standardisation, weighted standardisation is invariant to global brightness/contrast
    std_win = EigenfaceRecognizer(10, standardize=True, window=w).fit(X, y)
    assert np.allclose(std_win.prepare(queries), std_win.prepare(0.5 * queries + 0.3))
    with pytest.raises(ValueError):
        std_win.prepare(rng.random((2, 28, 23)))


def test_white_walls_are_rejected_as_not_a_face():
    rng = np.random.default_rng(1)
    # Build face-like smooth patterns so face space has low-frequency structure
    yy, xx = np.mgrid[0:112, 0:92]
    base = np.exp(-0.5 * (((yy - 56) / 30) ** 2 + ((xx - 46) / 24) ** 2))
    X = np.clip(base[None] + 0.15 * rng.normal(size=(30, 112, 92)), 0.0, 1.0)
    rec = build_recognizer({"a": X[:15], "b": X[15:]}, X, n_components=10, window=True)
    assert rec is not None
    flat_wall = np.full((112, 92), 0.85)
    noisy_wall = np.clip(0.85 + rng.normal(0.0, 0.01, (112, 92)), 0.0, 1.0)
    preds = rec.predict(np.stack([flat_wall, noisy_wall]))
    assert all(p.label == NOT_A_FACE for p in preds)


def test_single_person_still_enrolment_does_not_collapse_thresholds():
    rng = np.random.default_rng(2)
    bg = rng.random((80, 112, 92))
    still_face = rng.random((112, 92))
    # 30 near-identical frames of one person sitting still
    enrol = np.clip(still_face[None] + rng.normal(0.0, 0.002, (30, 112, 92)), 0.0, 1.0)
    rec = build_recognizer({"solo": enrol}, bg, n_components=20, window=True)
    assert rec is not None
    bg_dffs = rec.model.distance_from_face_space(rec.prepare(bg))
    assert rec.theta_face >= float(np.percentile(bg_dffs, 99))
    assert rec.theta_class > 0.1


def test_face_map_detector_rejects_empty_white_wall():
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:112, 0:92]
    face_like = np.exp(-0.5 * (((yy - 56) / 25) ** 2 + ((xx - 46) / 20) ** 2))
    bg = np.clip(face_like[None] + 0.12 * rng.normal(size=(40, 112, 92)), 0.0, 1.0)
    detector = build_face_map_detector(bg)
    assert np.isfinite(detector.threshold)
    wall = np.full((360, 640), 0.85)
    grad = np.clip(0.55 + 0.30 * (np.arange(640)[None, :] / 640.0), 0.0, 1.0)
    grad = np.broadcast_to(grad, (360, 640)).copy()
    assert detector.detect(wall) is None
    assert detector.detect(grad) is None


@pytest.mark.skipif(not (config.ATT_DIR / "s1" / "1.pgm").exists(), reason="AT&T data missing")
def test_demo_says_no_face_on_an_empty_scene(tmp_path):
    video = tmp_path / "empty.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    rng = np.random.default_rng(0)
    for _ in range(5):
        writer.write(rng.integers(90, 140, (480, 640, 3), dtype=np.uint8))
    writer.release()
    log = tmp_path / "frames.txt"
    out = subprocess.run([sys.executable, "-m", "eigenfaces.demo", "--video", str(video),
                          "--headless", "--max-frames", "5", "--log", str(log)],
                         check=True, capture_output=True, text=True).stdout
    assert out.count("no face") == 5
    assert log.read_text(encoding="utf-8").count("no face") == 5


def test_frame_line_lists_every_person():
    p = Prediction(label="ozan", nearest="ozan", distance=0.036, dffs=23.94, case=1)
    result = {"box": (1, 2, 3, 4), "enrolling": None, "label": "ozan", "prediction": p,
              "per_person": {"levent": 0.3112, "ozan": 0.036}}
    assert frame_line(12, result, 0.19) == ("frame   12: ozan  d=0.036 dffs=23.9 theta=0.190 "
                                            "levent=0.311 ozan=0.036")
    assert frame_line(3, {**result, "box": None}, 0.19) == "frame    3: no face"
