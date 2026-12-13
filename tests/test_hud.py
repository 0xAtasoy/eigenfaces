"""HUD primitives and live view / dashboard rendering (no camera needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

from eigenfaces import capture, config, hud
from eigenfaces.demo import PANEL_WIDTH, FrameResult, draw_panel, draw_view
from eigenfaces.recognition import NOT_A_FACE, UNKNOWN, Prediction
from eigenfaces.yunet import Face


def _fake_demo(enrolling: str | None = None, enrolled: bool = True, use_face_map: bool = True):
    """Build a lightweight stub with the attributes read by draw_view / draw_panel."""
    rec = (
        SimpleNamespace(
            theta_class=0.18,
            theta_face=42.0,
            metric="cosine",
            model=SimpleNamespace(n_components=30),
        )
        if enrolled
        else None
    )
    return SimpleNamespace(
        enrolling=enrolling,
        enrol_count=14 if enrolling else 0,
        enrol_step_index=3 if enrolling else 0,
        enrol_instruction="Look a bit UP" if enrolling else "",
        enrol_status="Capturing" if enrolling else "",
        enrol_progress=(14, 40) if enrolling else (0, 40),
        use_face_map=use_face_map,
        use_window=True,
        people=["ozan", "levent"],
        enrolled={"ozan": np.zeros((40, 112, 92))} if enrolled else {},
        recognizer=rec,
        face_map=SimpleNamespace(threshold=10.8, room=None),
    )


def test_ascii_text_and_gauge_handles_inf():
    assert hud.ascii_text("Ozan Yiğit — ÇĞÖŞÜ") == "Ozan Yigit  CGOSU"
    canvas = np.zeros((30, 120, 3), dtype=np.uint8)
    hud.draw_gauge(canvas, 10, 10, 100, 10, float("inf"), 60.0, 40.0, hud.GREY)
    # Full bar filled with GREY (excluding white threshold tick at x=77)
    assert tuple(canvas[15, 20]) == hud.GREY
    assert tuple(canvas[15, 105]) == hud.GREY


@pytest.mark.parametrize("height", [360, 480, 720])
def test_demo_view_and_panel_match_height_for_hstack(height):
    width = 640 if height < 700 else 1280
    frame = np.full((height, width, 3), 80, dtype=np.uint8)
    crop = np.full(config.CROP_SHAPE, 0.5, dtype=np.float32)
    demo = _fake_demo()

    cases = [
        FrameResult(),  # no face
        FrameResult(
            box=(120.0, 60.0, 180.0, 220.0),
            crop=crop,
            reconstruction=crop,
            label="ozan",
            eps_map=6.5,
            prediction=Prediction("ozan", "ozan", 0.05, 22.0, 1),
            per_person={"ozan": 0.05, "levent": 0.34},
        ),
        FrameResult(
            box=(10.0, 5.0, 180.0, 220.0),
            crop=crop,
            reconstruction=crop,
            label=UNKNOWN,
            prediction=Prediction(UNKNOWN, "ozan", 0.31, 28.0, 2),
            per_person={"ozan": 0.31, "levent": 0.42},
        ),
        FrameResult(
            box=(120.0, 60.0, 180.0, 220.0),
            crop=crop,
            reconstruction=crop,
            label=NOT_A_FACE,
            prediction=Prediction(NOT_A_FACE, "ozan", 0.5, float("inf"), 3),
        ),
    ]
    for result in cases:
        view = draw_view(frame, result, demo, fps=25.0)
        panel = draw_panel(result, demo, view.shape[0])
        assert view.shape == (height, width, 3) and view.dtype == np.uint8
        assert panel.shape == (height, PANEL_WIDTH, 3) and panel.dtype == np.uint8
        combined = np.hstack([view, panel])
        assert combined.shape == (height, width + PANEL_WIDTH, 3)

    # Enrolling & guide states without a trained model
    fresh = _fake_demo(enrolling="ozan", enrolled=False)
    enrol_res = FrameResult(
        box=(120.0, 60.0, 180.0, 220.0), guide=True, crop=crop, label="enrolling ozan 14/30"
    )
    combined = np.hstack([draw_view(frame, enrol_res, fresh, 30.0),
                          draw_panel(enrol_res, fresh, height)])
    assert combined.shape == (height, width + PANEL_WIDTH, 3)


@pytest.mark.parametrize("size", [(360, 640), (480, 640)])
def test_capture_view_renders_with_and_without_face(size):
    h, w = size
    frame = np.full((h, w, 3), 60, dtype=np.uint8)
    face = Face(
        box=(200.0, 100.0, 180.0, 210.0),
        landmarks=np.array([[250, 170], [330, 170], [290, 210], [260, 250], [320, 250]], float),
        score=0.95,
    )
    crop = np.full(config.CROP_SHAPE, 0.5, dtype=np.float32)

    with_face = capture.draw_capture_view(frame, face, crop, 8, 34, 40, "CAPTURING", hud.GREEN)
    no_face = capture.draw_capture_view(
        frame, None, None, 0, 0, 40, "NO FACE - LOOK AT CAMERA", hud.RED
    )
    assert with_face.shape == (h, w, 3) and with_face.dtype == np.uint8
    assert no_face.shape == (h, w, 3) and no_face.dtype == np.uint8
    assert not np.array_equal(with_face, frame)
    assert not np.array_equal(no_face, frame)
