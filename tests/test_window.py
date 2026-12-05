"""The paper's Gaussian window (eliminating the background) and the demo's "no face" output."""

import subprocess
import sys

import cv2
import numpy as np
import pytest

from eigenfaces import config
from eigenfaces.demo import frame_line
from eigenfaces.recognition import EigenfaceRecognizer, Prediction, gaussian_window


def test_gaussian_window_is_centred_symmetric_and_scales():
    w = gaussian_window()
    assert w.shape == config.CROP_SHAPE and 0 < w.min() < w.max() <= 1
    assert np.allclose(w, w[::-1]) and np.allclose(w, w[:, ::-1])
    # log of a Gaussian is a parabola: second difference = -1 / sigma²
    assert np.allclose(np.diff(np.log(w[:, 45]), 2), -1 / 40**2)
    assert np.allclose(np.diff(np.log(w[55, :]), 2), -1 / 30**2)
    half = gaussian_window((56, 46))                      # sigma scales with the crop size
    assert np.allclose(np.diff(np.log(half[:, 22]), 2), -1 / 20**2)


def test_window_equals_multiplying_the_images_first():
    rng = np.random.default_rng(0)
    X, y = rng.random((30, 112, 92)), np.repeat(np.arange(6), 5)
    w = gaussian_window()
    with_window = EigenfaceRecognizer(10, window=w).fit(X, y)
    by_hand = EigenfaceRecognizer(10).fit(X * w, y)
    queries = rng.random((5, 112, 92))
    assert np.allclose(with_window.match(queries)[1], by_hand.match(queries * w)[1])
    with pytest.raises(ValueError):
        with_window.prepare(rng.random((2, 28, 23)))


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
