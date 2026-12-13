"""Guided live enrolment of the demo: instructions, pauses and the 40 crops (no camera)."""

from types import SimpleNamespace

import numpy as np
import pytest

from eigenfaces import config
from eigenfaces.demo import ENROL_CROPS, ENROL_STEPS, Demo, draw_view


class Session:
    """A demo with one fake face and a fake clock, both controlled by the test."""

    def __init__(self, use_face_map=False):
        self.rng = np.random.default_rng(0)
        self.now = 0.0
        self.face_at = (200.0, 150.0)  # None: no face in the picture
        self.demo = Demo(self.rng.random((12, 112, 92)), SimpleNamespace(detect=self._detect),
                         ["levent", "berke"], n_components=5, use_face_map=use_face_map,
                         clock=lambda: self.now)

    def _detect(self, frame):
        if self.face_at is None:
            return []
        x, y = self.face_at
        landmarks = config.TEMPLATE * 2 + np.array([x, y])
        return [SimpleNamespace(box=(x, y, 184.0, 224.0), landmarks=landmarks)]

    def advance(self, seconds):
        """Run the demo at 10 frames per second; drawing has to work in every state."""
        for _ in range(round(seconds * 10)):
            self.now += 0.1
            frame = self.rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
            result = self.demo.step(frame)
            draw_view(frame, result, self.demo, 10.0)

    def enrol(self):
        """Enrol person 1 to the end; return ``{instruction: crops kept during it}`` in order."""
        self.demo.start_enrolment(1)
        kept = {}
        for _ in range(1000):
            instruction, before = self.demo.enrol_instruction, self.demo.enrol_count
            self.advance(0.1)
            kept[instruction] = kept.get(instruction, 0) + self.demo.enrol_count - before
            if self.demo.enrolling is None:
                return kept
        raise AssertionError("the enrolment did not finish")


def test_every_instruction_gives_four_crops():
    session = Session()
    assert session.enrol() == {step.text: 4 for step in ENROL_STEPS}
    assert ENROL_CROPS == 40
    assert session.demo.enrolled["levent"].shape == (40, *config.CROP_SHAPE)
    assert session.demo.recognizer is not None
    assert 25 < session.now < 45                        # seconds, not the 2 s of a burst


def test_no_crops_while_the_person_gets_ready():
    session = Session()
    session.demo.start_enrolment(1)
    session.advance(1.4)
    assert session.demo.enrol_count == 0 and "Get ready" in session.demo.enrol_status
    session.advance(0.3)
    assert session.demo.enrol_count == 1


@pytest.mark.parametrize(("face_at", "status"),
                         [(None, "No face"), ((-100.0, 150.0), "centre")])
def test_enrolment_pauses_without_a_usable_face(face_at, status):
    session = Session()
    session.demo.start_enrolment(1)
    session.advance(2.0)
    count, good_place = session.demo.enrol_count, session.face_at
    session.face_at = face_at
    session.advance(3.0)
    assert session.demo.enrol_count == count and status in session.demo.enrol_status
    session.face_at = good_place
    session.advance(1.0)
    assert session.demo.enrol_count > count


def test_restarting_an_enrolment_starts_from_the_first_instruction():
    session = Session()
    session.demo.start_enrolment(1)
    session.advance(8.0)
    assert session.demo.enrol_instruction != ENROL_STEPS[0].text
    session.demo.start_enrolment(2)
    assert session.demo.enrol_count == 0
    assert session.demo.enrol_instruction == ENROL_STEPS[0].text


def test_guide_box_mode_never_asks_to_change_the_distance():
    session = Session(use_face_map=True)
    kept = session.enrol()
    assert sum(kept.values()) == 40
    assert not any("CLOSER" in text or "FURTHER" in text for text in kept)


def test_enrolment_teaches_our_detector_the_room():
    session = Session()
    assert session.demo.face_map.room is None
    session.enrol()
    assert session.demo.face_map.room is not None and np.isfinite(session.demo.face_map.threshold)
    session.demo.reset()
    assert session.demo.face_map.room is None
