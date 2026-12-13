"""Live webcam demo: ``eigenfaces-demo``.

Recognises the people in front of the camera with Improved Eigenfaces and rejects strangers and
non-faces with the two thresholds of the paper. The pipeline for every frame:

1. locate the face (YuNet or our face map) and cut out an aligned 112 x 92 grey crop;
2. multiply the crop by the paper's Gaussian window, σ = (40, 30) pixels, centred on the face
   ("eliminating the background"; ``--no-window`` switches it off);
3. standardise the crop (zero mean, unit standard deviation) and project it into face space;
4. find the nearest enrolled image (cosine distance, 1-NN) and apply the thresholds:

- ``θ_class`` (distance to the nearest enrolled image) is calibrated at a target false accept
  rate (``--far``) on strangers: the aligned AT&T faces and the enrolled people mistaken for
  each other (impostors);
- ``θ_face`` (distance from face space) is 1.6 times the 99th percentile of the enrolled crops.

Faces are located by YuNet (a helper that only finds faces) or by our own face-map detector
(distance from face space at every position, :mod:`eigenfaces.face_map`); key D switches.

People are enrolled live (keys 1-9 for the names given with ``--people``) or from their photos
in ``data/team`` (``--from-photos``). The live enrolment gives instructions (look straight, turn
left, ...) and keeps a few crops for each, so that the crops are not all the same.

``--headless`` runs without a window and prints one line per frame, for tests with ``--video``;
``--log FILE`` writes the same lines to a file, also in the live window, so that a live test can
be evaluated afterwards.
"""

import argparse
import sys
import time
import unicodedata
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TextIO

import cv2
import numpy as np

from eigenfaces import config
from eigenfaces.align import align_face, crop_box, outside_fraction, standardize, to_grey
from eigenfaces.camera import CameraError, FrameSource
from eigenfaces.data import (
    load_att_aligned_cached,
    load_person_photos,
    read_image,
    read_roles,
    write_image,
)
from eigenfaces.eigenfaces import fit_eigenfaces
from eigenfaces.face_map import Box, FaceMapDetector, box_sum, room_windows
from eigenfaces.recognition import (
    NOT_A_FACE,
    UNKNOWN,
    EigenfaceRecognizer,
    Prediction,
    gaussian_window,
    pairwise_distances,
)
from eigenfaces.yunet import YuNet

DETECTOR_WINDOW = (28, 23)  # (h, w) of the face space of our detector: 112 x 92 / 4
MIN_STD_FLOOR = 0.04  # a plain wall on our webcam: grey-level std 0.04-0.09, a face 0.17-0.21
MIN_STD_SHARE = 0.55  # min_std = max(floor, share x median std of the enrolled crops)
MIN_STD_NO_ENROLMENT = 0.08
ROOM_COMPONENTS = 20  # eigenvectors of the room space of our detector
ROOM_MIN_WINDOWS = 100  # fewer room windows: no room space
THETA_FACE_FACTOR = 1.6  # θ_face = factor x 99th percentile of the enrolled crops' ε
GUIDE_HEIGHT = 0.62  # height of the guide box as a share of the frame height
ENROL_PER_STEP = 4  # crops kept for every enrolment instruction (ENROL_STEPS)
ENROL_INTERVAL_S = 0.4  # seconds between two of these crops
ENROL_SETTLE_S = 1.5  # seconds to follow a new instruction before its first crop
ENROL_MAX_OUTSIDE = 0.05  # skip frames where more of the aligned crop lies outside the picture
LABEL_HISTORY = 7  # the shown label is the majority of the last 7 frames
FULL_SEARCH_EVERY = 15  # frames between two full face-map searches while tracking
SMOOTH_OLD = 0.6  # box = 0.6 old + 0.4 new
JUMP_SHARE = 0.6  # a centre jump of more than 60 % of the box width starts a new track
MOTION_SIZE = (160, 120)  # (width, height) of the frames compared for motion
MOTION_LAG = 5  # compare with the frame 5 steps back
MOTION_LEVEL = 0.06  # grey-level difference that counts as motion
MOTION_DILATE = 15  # the motion mask is dilated by a 15 x 15 square
PANEL_WIDTH = 420
TRACKBAR_MAX = 1000
WINDOW = "eigenfaces-demo"
TRACKBAR = "theta_class x1000"

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GREEN, _RED, _GREY = (0, 200, 0), (0, 0, 255), (160, 160, 160)  # BGR
_YELLOW, _WHITE, _BLACK = (0, 255, 255), (255, 255, 255), (0, 0, 0)
_TURKISH = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


class EnrolStep(NamedTuple):
    """One instruction of the live enrolment."""

    text: str
    settle: float = ENROL_SETTLE_S
    changes_distance: bool = False  # not possible with the guide box of our detector


ENROL_STEPS = (
    EnrolStep("Look straight into the camera"),
    EnrolStep("Turn your head a bit LEFT"),
    EnrolStep("Turn your head a bit RIGHT"),
    EnrolStep("Look a bit UP"),
    EnrolStep("Look a bit DOWN"),
    EnrolStep("Smile"),
    EnrolStep("Come a bit CLOSER", changes_distance=True),
    EnrolStep("Move a bit FURTHER away", changes_distance=True),
    EnrolStep("Take your GLASSES off (none: look straight)", settle=4.0),
    EnrolStep("Look straight again"),
)
ENROL_CROPS = ENROL_PER_STEP * len(ENROL_STEPS)


# -- building the models ----------------------------------------------------------------------


def _small_crops(crops: np.ndarray) -> np.ndarray:
    """Resize ``(n, 112, 92)`` crops to the detector window, as rows ``(n, 28 * 23)``."""
    h, w = DETECTOR_WINDOW
    small = [cv2.resize(np.asarray(c, dtype=np.float64), (w, h), interpolation=cv2.INTER_AREA)
             for c in crops]
    return np.stack(small).reshape(len(small), -1)


def build_face_map_detector(
    background: np.ndarray,
    enrolled: dict[str, np.ndarray] | None = None,
    n_components: int = 20,
    room: np.ndarray | None = None,
) -> FaceMapDetector:
    """Build our face-map detector from the AT&T crops and the enrolled crops.

    The face space is made of the standardised crops resized to 28 x 23: the aligned AT&T faces
    PLUS the enrolled faces. On our webcam, a face space of AT&T faces alone found a bright wall
    closer to face space than a real webcam face; with the enrolled faces from the same camera
    the face map finds the face.

    Windows flatter than ``min_std`` are skipped, with ``min_std = max(0.04, 0.55 x the median
    grey-level standard deviation of the enrolled 28 x 23 crops)`` (0.08 without enrolment):
    on our webcam a plain wall has a standard deviation of 0.04-0.09, a face 0.17-0.21.

    With ``room`` windows (what the camera sees beside the face, collected while enrolling) the
    detector also gets an eigenspace of the room and a threshold calibrated on the enrolled faces
    and the room windows; so it can also say "no face".

    Parameters
    ----------
    background : np.ndarray
        ``(n, 112, 92)`` aligned face crops (AT&T).
    enrolled : dict, optional
        ``{name: (m, 112, 92) crops}`` of the enrolled people.
    n_components : int
        Number of eigenfaces.
    room : np.ndarray, optional
        ``(m, 28 * 23)`` standardised room windows (:func:`eigenfaces.face_map.room_windows`).

    Returns
    -------
    FaceMapDetector
        Detector with the default face heights.
    """
    rows = [_small_crops(background)]
    enrolled_rows = [_small_crops(c) for c in (enrolled or {}).values() if len(c)]
    if enrolled_rows:
        stacked = np.vstack(enrolled_rows)
        min_std = max(MIN_STD_FLOOR, MIN_STD_SHARE * float(np.median(stacked.std(axis=1))))
        rows += enrolled_rows
    else:
        min_std = MIN_STD_NO_ENROLMENT
    training = standardize(np.vstack(rows))
    model = fit_eigenfaces(training, min(n_components, len(training) - 1))
    if room is None or len(room) < ROOM_MIN_WINDOWS or not enrolled_rows:
        return FaceMapDetector(model, DETECTOR_WINDOW, min_std=min_std)
    space = fit_eigenfaces(room)
    space = space.truncate(min(ROOM_COMPONENTS, space.n_components))
    detector = FaceMapDetector(model, DETECTOR_WINDOW, min_std=min_std, room=space)
    detector.calibrate(standardize(stacked), room)
    return detector


def build_recognizer(
    enrolled: dict[str, np.ndarray],
    background: np.ndarray,
    n_components: int = 30,
    far: float = 0.01,
    window: bool = True,
) -> EigenfaceRecognizer | None:
    """Fit Improved Eigenfaces to the enrolled people and calibrate both thresholds.

    With ``window`` every crop (enrolled, background and query) is multiplied by the paper's
    Gaussian window σ = (40, 30) before standardisation (:func:`gaussian_window`).

    ``θ_class`` accepts at most a share ``far`` of the strangers: the background faces and the
    enrolled people mistaken for each other (impostors); it is pulled towards the genuine
    distances of the enrolled people if the strangers are far away (see
    :meth:`EigenfaceRecognizer.calibrate`). ``θ_face`` is 1.6 times the 99th percentile of the
    distance from face space of the enrolled crops.

    Parameters
    ----------
    enrolled : dict
        ``{name: (m, 112, 92) crops}``; each person's crops in capture order.
    background : np.ndarray
        ``(n, 112, 92)`` faces of other people (AT&T), used for face space and as strangers.
    n_components : int
        Number of eigenfaces ``M'``.
    far : float
        Target false accept rate.
    window : bool
        Use the Gaussian window.

    Returns
    -------
    EigenfaceRecognizer or None
        The fitted recognizer, ``None`` if nobody is enrolled.
    """
    people = {name: crops for name, crops in enrolled.items() if len(crops)}
    if not people:
        return None
    X = np.concatenate(list(people.values()))
    y = np.concatenate([[name] * len(crops) for name, crops in people.items()])
    mask = gaussian_window(X.shape[1:]) if window else None
    recognizer = EigenfaceRecognizer(n_components, "cosine", "1nn", standardize=True, window=mask)
    recognizer.fit(X, y, background=background)
    strangers = recognizer.match(background)[1]
    impostors = recognizer.impostor_distances(X, y)
    genuine = recognizer.genuine_distances(X, y, gap=2)
    recognizer.calibrate([strangers, impostors], far, genuine=genuine)
    dffs = recognizer.model.distance_from_face_space(recognizer.prepare(X))
    recognizer.theta_face = THETA_FACE_FACTOR * float(np.percentile(dffs, 99))
    print(f"face space rebuilt (Gaussian window {'on' if window else 'off'}): "
          f"theta_class = {recognizer.theta_class:.4f} (FAR {100 * far:g} %), "
          f"theta_face = {recognizer.theta_face:.2f}", flush=True)
    return recognizer


def guide_box(frame_shape: tuple[int, ...]) -> Box:
    """Centred box with the 112 x 92 layout of the crops, 62 % of the frame height.

    Parameters
    ----------
    frame_shape : tuple of int
        Shape of the frame, ``(H, W)`` or ``(H, W, channels)``.

    Returns
    -------
    tuple of float
        ``(x, y, w, h)`` in frame pixels.
    """
    height, width = frame_shape[:2]
    h = GUIDE_HEIGHT * height
    w = h * config.CROP_SHAPE[1] / config.CROP_SHAPE[0]
    return ((width - w) / 2, (height - h) / 2, w, h)


def motion_prior(
    current: np.ndarray, earlier: np.ndarray, frame_shape: tuple[int, ...]
) -> np.ndarray:
    """Where the picture moves: the paper locates the head by motion first.

    Parameters
    ----------
    current, earlier : np.ndarray
        Grey 160 x 120 frames, now and ``MOTION_LAG`` frames back.
    frame_shape : tuple of int
        Shape of the full frame to return the map for.

    Returns
    -------
    np.ndarray
        ``(H, W)`` float map in [0, 1]: 1 where the grey level changed by more than 0.06,
        dilated by a 15 x 15 square.
    """
    moving = (np.abs(current - earlier) > MOTION_LEVEL).astype(np.float64)
    pad = MOTION_DILATE // 2
    dilated = box_sum(np.pad(moving, pad), (MOTION_DILATE, MOTION_DILATE)) > 0.5
    height, width = frame_shape[:2]
    return cv2.resize(dilated.astype(np.float64), (width, height),
                      interpolation=cv2.INTER_LINEAR)


def jumped(old: Box, new: Box) -> bool:
    """Return True if the box centre moved by more than 60 % of the old box width."""
    dx = (new[0] + new[2] / 2) - (old[0] + old[2] / 2)
    dy = (new[1] + new[3] / 2) - (old[1] + old[3] / 2)
    return float(np.hypot(dx, dy)) > JUMP_SHARE * old[2]


def majority(labels: Sequence[str]) -> str:
    """Most frequent label; on a tie the most recent of the tied labels."""
    counts = Counter(labels)
    best = max(counts.values())
    return next(label for label in reversed(labels) if counts[label] == best)


# -- the demo state -----------------------------------------------------------------------------


@dataclass
class FrameResult:
    """What the demo found in one frame.

    Attributes
    ----------
    box : tuple of float or None
        ``(x, y, w, h)`` of the face (or of the guide box).
    guide : bool
        ``box`` is the guide box (our detector before enrolment, or while enrolling).
    crop : np.ndarray or None
        ``(112, 92)`` crop that was recognised or enrolled.
    prediction : Prediction or None
        Recognition of this frame.
    label : str
        Shown label: majority of the last frames, or the enrolment status.
    reconstruction : np.ndarray or None
        The crop as the model sees it (after the window and standardisation), rebuilt from
        face space and shown in the grey levels of the windowed crop.
    eps_map : float
        Score of our detector's window: ``ε``, or ``ε² − ε_room²`` once it knows the room
        (NaN with YuNet).
    enrolling : str or None
        Name of the person being enrolled in this frame.
    off_frame : bool
        While enrolling: the face runs off the picture, so the crop is not kept.
    per_person : dict
        ``{name: distance}`` to each enrolled person's nearest enrolment image.
    """

    box: Box | None = None
    guide: bool = False
    crop: np.ndarray | None = None
    prediction: Prediction | None = None
    label: str = ""
    reconstruction: np.ndarray | None = None
    eps_map: float = float("nan")
    enrolling: str | None = None
    off_frame: bool = False
    per_person: dict[str, float] = field(default_factory=dict)


class Demo:
    """State of the live demo: enrolled people, models, tracking and the label history.

    Parameters
    ----------
    background : np.ndarray
        ``(n, 112, 92)`` aligned AT&T crops (face space and strangers).
    yunet : YuNet
        Face locator.
    people : sequence of str
        Names for the keys 1-9.
    n_components : int
        Number of eigenfaces of the recognizer.
    far : float
        Target false accept rate of ``θ_class``.
    use_face_map : bool
        Start with our face-map detector instead of YuNet.
    use_window : bool
        Multiply the crops by the paper's Gaussian window (see :func:`build_recognizer`).
    clock : callable
        Current time in seconds; paces the enrolment (the tests pass a fake clock).
    """

    def __init__(
        self,
        background: np.ndarray,
        yunet: YuNet,
        people: Sequence[str] = (),
        n_components: int = 30,
        far: float = 0.01,
        use_face_map: bool = False,
        use_window: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.background = background
        self.yunet = yunet
        self.people = list(people)[:9]
        self.n_components = n_components
        self.far = far
        self.use_face_map = use_face_map
        self.use_window = use_window
        self.enrolled: dict[str, np.ndarray] = {}
        self.room: dict[str, np.ndarray] = {}  # room windows seen while enrolling each person
        self.recognizer: EigenfaceRecognizer | None = None
        self.face_map = build_face_map_detector(background)
        self.builds = 0  # counts rebuilds, so that the window can sync its trackbar
        self.enrolling: str | None = None
        self.enrol_status = ""  # what the enrolment is waiting for, shown in the window
        self._clock = clock
        self._enrol_crops: list[np.ndarray] = []
        self._enrol_room: list[np.ndarray] = []
        self._rng = np.random.default_rng(config.SEED)
        self._enrol_step = 0
        self._next_crop_at = 0.0
        self._track: Box | None = None
        self._labels: deque[str] = deque(maxlen=LABEL_HISTORY)
        self._motion: deque[np.ndarray] = deque(maxlen=MOTION_LAG + 1)
        self._frame_index = 0

    @property
    def detector_name(self) -> str:
        """Name of the active face locator."""
        return "face map (ours)" if self.use_face_map else "YuNet (helper)"

    # -- enrolment and models ---------------------------------------------------------------

    def add_person(self, name: str, crops: np.ndarray, room: Sequence[np.ndarray] = ()) -> None:
        """Enrol (or re-enrol) a person from crops, without rebuilding the models.

        ``room`` holds the room windows of the same frames (see :meth:`room_of`).
        """
        self.enrolled[name] = np.asarray(crops, dtype=np.float64)
        self.room[name] = np.vstack([np.empty((0, DETECTOR_WINDOW[0] * DETECTOR_WINDOW[1])),
                                     *room])
        print(f"enrolled {name}: {len(crops)} crops", flush=True)

    def room_of(self, grey: np.ndarray, face: Box) -> np.ndarray:
        """Random windows beside the face: what our detector must not mistake for a face."""
        return room_windows(grey, face, DETECTOR_WINDOW, self._rng)

    def rebuild(self) -> None:
        """Rebuild the recognizer and our detector from the enrolled people."""
        self.recognizer = build_recognizer(self.enrolled, self.background, self.n_components,
                                           self.far, window=self.use_window)
        room = np.vstack(list(self.room.values())) if self.room else None
        self.face_map = build_face_map_detector(self.background, self.enrolled or None, room=room)
        self.builds += 1
        self.reset_tracking()

    def start_enrolment(self, key: int) -> None:
        """Start enrolling the person of key ``1-9``."""
        if not 1 <= key <= len(self.people):
            print(f"no person for key {key}; give names with --people", flush=True)
            return
        self.enrolling = self.people[key - 1]
        self.enrol_status = "Get ready"
        self._enrol_crops, self._enrol_room = [], []
        self._begin_enrol_step(0)
        self.reset_tracking()

    @property
    def enrol_count(self) -> int:
        """Number of crops kept so far in the current enrolment."""
        return len(self._enrol_crops)

    @property
    def enrol_instruction(self) -> str:
        """What the person being enrolled should do now."""
        step = ENROL_STEPS[self._enrol_step]
        if step.changes_distance and self.use_face_map:  # the face must stay in the guide box
            step = ENROL_STEPS[0]
        return step.text

    def _begin_enrol_step(self, index: int) -> None:
        """Give instruction ``index`` and leave the person time to follow it."""
        self._enrol_step = index
        self._next_crop_at = self._clock() + ENROL_STEPS[index].settle

    def _enrol(self, result: FrameResult, grey: np.ndarray) -> None:
        """Keep the crop of this frame if it is time for one; finish after the last crop."""
        name, now = self.enrolling, self._clock()
        new_step = self.enrol_count % ENROL_PER_STEP == 0  # no crop for this instruction yet
        if result.crop is None:
            self.enrol_status = "No face - look into the camera"
        elif result.off_frame:
            self.enrol_status = "Too close or at the edge - move to the centre"
        elif now >= self._next_crop_at:
            self.enrol_status = "Capturing"
            self._enrol_crops.append(result.crop)
            self._enrol_room.append(self.room_of(grey, result.box))
            self._next_crop_at = now + ENROL_INTERVAL_S
            if self.enrol_count % ENROL_PER_STEP == 0 and self.enrol_count < ENROL_CROPS:
                self._begin_enrol_step(self._enrol_step + 1)
        elif new_step:
            self.enrol_status = f"Get ready ... {self._next_crop_at - now:.1f} s"
        result.label = f"enrolling {name} {self.enrol_count}/{ENROL_CROPS}"
        if self.enrol_count == ENROL_CROPS:
            self.enrolling = None
            self.add_person(name, np.stack(self._enrol_crops), self._enrol_room)
            self.rebuild()

    def reset(self) -> None:
        """Forget every enrolled person and the tracking."""
        self.enrolled, self.room = {}, {}
        self.enrolling = None
        self.rebuild()

    def reset_tracking(self) -> None:
        """Clear the tracked box and the label history."""
        self._track = None
        self._labels.clear()

    def toggle_detector(self) -> None:
        """Switch between YuNet and our face-map detector."""
        self.use_face_map = not self.use_face_map
        self.reset_tracking()

    def scale_theta_face(self, factor: float) -> None:
        """Multiply ``θ_face`` by a factor (keys [ and ])."""
        if self.recognizer is not None:
            self.recognizer.theta_face *= factor

    # -- one frame --------------------------------------------------------------------------

    def step(self, frame: np.ndarray) -> FrameResult:
        """Locate, enrol or recognise the face in one BGR frame."""
        self._frame_index += 1
        grey = to_grey(frame)
        self._motion.append(cv2.resize(grey, MOTION_SIZE, interpolation=cv2.INTER_AREA))
        result = self._locate(frame, grey)
        result.enrolling = self.enrolling
        if self.enrolling:
            self._enrol(result, grey)
            return result
        if result.crop is None:
            return result

        if self.recognizer is not None:
            prediction = self.recognizer.predict(result.crop[None])[0]
            self._labels.append(prediction.label)
            result.prediction = prediction
            result.label = majority(self._labels)
            result.reconstruction = self._reconstruct(result.crop)
            result.per_person = self._per_person(result.crop)
        return result

    def _per_person(self, crop: np.ndarray) -> dict[str, float]:
        """Distance of a crop to each enrolled person's nearest reference."""
        rec = self.recognizer
        if rec is None or rec.references is None:
            return {}
        d = pairwise_distances(rec.weights(crop[None]), rec.references, rec.metric)[0]
        labels = rec.reference_labels
        return {str(name): float(d[labels == name].min()) for name in dict.fromkeys(labels)}

    def _locate(self, frame: np.ndarray, grey: np.ndarray) -> FrameResult:
        """Find the face box and its 112 x 92 crop with the active detector."""
        if not self.use_face_map:
            faces = self.yunet.detect(frame)
            if not faces:
                return FrameResult()
            box, landmarks = faces[0].box, faces[0].landmarks
            if self._track is not None and jumped(self._track, box):
                self._labels.clear()
            self._track = box
            off_frame = (self.enrolling is not None
                         and outside_fraction(landmarks, frame.shape) > ENROL_MAX_OUTSIDE)
            return FrameResult(box=box, crop=align_face(frame, landmarks), off_frame=off_frame)

        if self.enrolling or self.recognizer is None:  # our detector needs enrolled faces
            box = guide_box(frame.shape)
            return FrameResult(box=box, guide=True, crop=crop_box(grey, box))

        found = None
        if self._track is not None:  # (a) tracking near the smoothed previous box
            found = self.face_map.detect(grey, near=self._track)
        if found is None or self._frame_index % FULL_SEARCH_EVERY == 0:  # (b) full search
            prior = None
            if len(self._motion) == self._motion.maxlen:
                prior = motion_prior(self._motion[-1], self._motion[0], grey.shape)
            full = self.face_map.detect(grey, prior=prior)
            if full is not None and (found is None or full[1] < found[1]):
                found = full
        if found is None:
            self.reset_tracking()
            return FrameResult()
        box, eps = found
        if self._track is not None and jumped(self._track, box):
            self.reset_tracking()
        if self._track is None:
            self._track = box
        else:
            self._track = tuple(SMOOTH_OLD * o + (1 - SMOOTH_OLD) * n
                                for o, n in zip(self._track, box, strict=True))
        return FrameResult(box=self._track, crop=crop_box(grey, self._track), eps_map=eps)

    def _reconstruct(self, crop: np.ndarray) -> np.ndarray | None:
        """Rebuild the crop as the model sees it (after window and standardisation).

        The result is shown in the grey levels of the windowed crop.
        """
        rec = self.recognizer
        if rec is None or rec.model is None:
            return None
        rebuilt = rec.model.reconstruct(rec.model.project(rec.prepare(crop[None])))[0]
        seen = crop.ravel() if rec.window is None else crop.ravel() * rec.window
        if rec.standardize:
            rebuilt = rebuilt * seen.std() + seen.mean()
        return np.clip(rebuilt.reshape(crop.shape), 0.0, 1.0)


# -- drawing ------------------------------------------------------------------------------------


def _ascii(text: str) -> str:
    """OpenCV draws ASCII only: Turkish letters become their base letter, others are dropped."""
    text = unicodedata.normalize("NFKD", text.translate(_TURKISH))
    return text.encode("ascii", "ignore").decode("ascii")


def _text(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, ...],
          scale: float = 0.6, thickness: int = 2) -> None:
    """Draw text with a dark outline so that it is readable on any background."""
    text = _ascii(text)
    cv2.putText(image, text, origin, _FONT, scale, _BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, _FONT, scale, color, thickness, cv2.LINE_AA)


def _label_color(result: FrameResult, demo: Demo) -> tuple[int, int, int]:
    """Green for a known person, red for Unknown, grey for Not a face, yellow while enrolling."""
    if demo.enrolling or result.guide:
        return _YELLOW
    if result.label == UNKNOWN:
        return _RED
    if result.label == NOT_A_FACE:
        return _GREY
    return _GREEN


def draw_view(frame: np.ndarray, result: FrameResult, demo: Demo, fps: float) -> np.ndarray:
    """Camera view with the face box, its label, the detector name and the frame rate."""
    view = frame.copy()
    color = _label_color(result, demo)
    if result.box is not None:
        x, y, w, h = (int(round(v)) for v in result.box)
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        if result.guide:
            eye_y = y + int(round(h * config.TEMPLATE[0, 1] / config.CROP_SHAPE[0]))
            cv2.line(view, (x, eye_y), (x + w, eye_y), _YELLOW, 1, cv2.LINE_AA)
        if result.label:
            _text(view, result.label, (x, max(25, y - 10)), color, 0.8)
    elif not demo.enrolling:
        _text(view, "no face", (10, 30), _GREY, 0.8)
    if demo.enrolling:
        _text(view, demo.enrol_instruction, (10, 30), _YELLOW, 0.75)
        _text(view, f"{demo.enrol_count}/{ENROL_CROPS}  {demo.enrol_status}",
              (10, view.shape[0] - 20), _YELLOW, 0.65)
    elif result.guide:
        first = demo.people[0] if demo.people else "a name given with --people"
        _text(view, "face in the box, eyes on the line, then press 1", (10, view.shape[0] - 45),
              _YELLOW, 0.6)
        _text(view, f"(key 1 enrols {first})", (10, view.shape[0] - 20), _YELLOW, 0.5)
    _text(view, f"{demo.detector_name}   {fps:.1f} FPS", (10, view.shape[0] - 70), _WHITE, 0.6)
    return view


def _paste(panel: np.ndarray, image: np.ndarray, x: int, y: int, scale: float) -> int:
    """Paste a grey [0, 1] image into the panel; return its height."""
    shown = cv2.resize((np.clip(image, 0, 1) * 255).round().astype(np.uint8), None, fx=scale,
                       fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = shown.shape
    h, w = min(h, panel.shape[0] - y), min(w, panel.shape[1] - x)
    if h > 0 and w > 0:
        panel[y:y + h, x:x + w] = cv2.cvtColor(shown[:h, :w], cv2.COLOR_GRAY2BGR)
    return h


def draw_panel(result: FrameResult, demo: Demo, height: int) -> np.ndarray:
    """Side panel: crop, reconstruction, thresholds, distances, enrolled people, keys."""
    panel = np.full((height, PANEL_WIDTH, 3), 30, dtype=np.uint8)
    scale = 1.5
    _text(panel, "input crop", (12, 22), _WHITE, 0.5, 1)
    _text(panel, "rebuilt from face space", (212, 22), _WHITE, 0.5, 1)
    top = 30
    shown = 0
    if result.crop is not None:
        shown = _paste(panel, result.crop, 12, top, scale)
    if result.reconstruction is not None:
        shown = max(shown, _paste(panel, result.reconstruction, 212, top, scale))
    y = top + max(shown, int(config.CROP_SHAPE[0] * scale)) + 26

    rec, pred = demo.recognizer, result.prediction
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if rec is None:
        lines.append(("theta_class -   theta_face -   (nobody enrolled)", _WHITE))
    else:
        lines.append((f"theta_class {rec.theta_class:.3f}   theta_face {rec.theta_face:.1f}",
                      _WHITE))
    if pred is not None and rec is not None:
        near_class = pred.distance < rec.theta_class
        near_face = pred.dffs < rec.theta_face
        lines += [
            (f"nearest: {pred.nearest}", _WHITE),
            (f"distance {pred.distance:.3f} {'<' if near_class else '>='} theta_class",
             _GREEN if near_class else _RED),
            (f"dist. from face space {pred.dffs:.1f} {'<' if near_face else '>='} theta_face",
             _GREEN if near_face else _GREY),
        ]
    else:
        lines += [("nearest: -", _WHITE), ("distance -", _WHITE),
                  ("dist. from face space -", _WHITE)]
    eps = "-" if np.isnan(result.eps_map) else f"{result.eps_map:.2f}"
    lines.append((f"face-map score {eps}   ({demo.detector_name})", _WHITE))
    people = ", ".join(f"{n} ({len(c)})" for n, c in demo.enrolled.items()) or "nobody"
    lines.append((f"enrolled: {people}", _WHITE))
    lines.append(("", _WHITE))
    keys = ", ".join(f"{i} {n}" for i, n in enumerate(demo.people, start=1)) or "use --people"
    lines += [(f"1-9 enrol: {keys}", _YELLOW),
              ("D detector   R reset   [ ] theta_face x0.9 / x1.1", _YELLOW),
              ("P screenshot   Q / ESC quit", _YELLOW)]
    for text, color in lines:
        if y > height - 6:
            break
        _text(panel, text, (12, y), color, 0.5, 1)
        y += 22
    return panel


# -- running ------------------------------------------------------------------------------------


def frame_line(number: int, result: Mapping, theta_class: float) -> str:
    """One line per frame for ``--headless`` and ``--log``.

    Example: ``frame   12: levent  d=0.036 dffs=23.9 theta=0.190 levent=0.036 ozan=0.311``
    (label, distance to the nearest enrolled image, distance from face space, ``θ_class`` and
    the distance to every enrolled person). Without a face box the line ends with ``no face``,
    while enrolling with ``enrolling <name>``.

    Parameters
    ----------
    number : int
        Frame number.
    result : Mapping
        The fields of a :class:`FrameResult` (``vars(result)``): ``box``, ``enrolling``,
        ``label``, ``prediction`` and ``per_person``.
    theta_class : float
        Current ``θ_class``.

    Returns
    -------
    str
        The line, without a line break.
    """
    head = f"frame {number:4d}: "
    if result["box"] is None:
        return head + "no face"
    if result.get("enrolling"):
        return head + f"enrolling {result['enrolling']}"
    prediction = result.get("prediction")
    if prediction is None:
        return head + (result.get("label") or "-")
    people = " ".join(f"{name}={d:.3f}" for name, d in result.get("per_person", {}).items())
    line = (f"{head}{result['label']}  d={prediction.distance:.3f} dffs={prediction.dffs:.1f} "
            f"theta={theta_class:.3f}")
    return f"{line} {people}" if people else line


def _theta_class(demo: Demo) -> float:
    """Return the current ``θ_class`` (NaN before anybody is enrolled)."""
    return demo.recognizer.theta_class if demo.recognizer is not None else float("nan")


def run_headless(
    demo: Demo, source: FrameSource, max_frames: int | None, log: TextIO | None = None
) -> None:
    """Run without a window and print one line per frame (:func:`frame_line`)."""
    index = 0
    while max_frames is None or index < max_frames:
        result = demo.step(source.read())
        index += 1
        line = frame_line(index, vars(result), _theta_class(demo))
        print(line, flush=True)
        if log is not None:
            log.write(line + "\n")


def run_window(
    demo: Demo, source: FrameSource, max_frames: int | None, log: TextIO | None = None
) -> None:
    """Show the demo window and handle the keys until Q / ESC or the window is closed."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    syncing = {"now": False}

    def on_trackbar(position: int) -> None:
        if not syncing["now"] and demo.recognizer is not None:
            demo.recognizer.theta_class = position / TRACKBAR_MAX

    cv2.createTrackbar(TRACKBAR, WINDOW, 0, TRACKBAR_MAX, on_trackbar)
    synced_build, fps, last, index = -1, 0.0, time.perf_counter(), 0
    while max_frames is None or index < max_frames:
        frame = source.read()
        result = demo.step(frame)
        index += 1
        if log is not None:
            log.write(frame_line(index, vars(result), _theta_class(demo)) + "\n")
        now = time.perf_counter()
        fps = 1.0 / max(now - last, 1e-6) if fps == 0 else 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        if demo.builds != synced_build and demo.recognizer is not None:  # after a rebuild
            syncing["now"] = True
            position = round(min(demo.recognizer.theta_class, 1.0) * TRACKBAR_MAX)
            cv2.setTrackbarPos(TRACKBAR, WINDOW, position)
            syncing["now"] = False
            synced_build = demo.builds

        view = draw_view(frame, result, demo, fps)
        view = np.hstack([view, draw_panel(result, demo, view.shape[0])])
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if ord("1") <= key <= ord("9"):
            demo.start_enrolment(key - ord("0"))
        elif key in (ord("d"), ord("D")):
            demo.toggle_detector()
        elif key in (ord("r"), ord("R")):
            demo.reset()
        elif key == ord("["):
            demo.scale_theta_face(0.9)
        elif key == ord("]"):
            demo.scale_theta_face(1.1)
        elif key in (ord("p"), ord("P")):
            path = config.RESULTS_DIR / f"demo_{time.strftime('%Y%m%d_%H%M%S')}.png"
            write_image(path, view)
            print(f"screenshot: {path}", flush=True)
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # window closed
            break
    cv2.destroyAllWindows()


def enrol_from_photos(demo: Demo) -> None:
    """Enrol the "enrolled" members of ``data/team/roles.json`` from their photos."""
    roles = read_roles(config.TEAM_DIR)
    for name in roles["enrolled"]:
        folder = config.TEAM_DIR / name
        crops, paths = (load_person_photos(folder, demo.yunet) if folder.is_dir()
                        else (np.empty(0), []))
        if len(crops):
            frames = [read_image(path) for path in paths]
            demo.add_person(name, crops, [demo.room_of(f, demo.yunet.detect(f)[0].box)
                                          for f in frames])
        else:
            print(f"no photos with a face for {name} in {folder}", flush=True)
    demo.rebuild()


def main(argv: list[str] | None = None) -> int:
    """Command line entry point of ``eigenfaces-demo``."""
    parser = argparse.ArgumentParser(
        prog="eigenfaces-demo",
        description="Live Eigenfaces demo: enrol people, recognise them, reject strangers.",
    )
    parser.add_argument("--people", nargs="+", default=[], metavar="NAME",
                        help="names for the keys 1-9, which enrol them live")
    parser.add_argument("--from-photos", action="store_true",
                        help="enrol the 'enrolled' members of data/team/roles.json from photos")
    parser.add_argument("--camera", type=int, default=None,
                        help="camera index (default: first working camera)")
    parser.add_argument("--video", type=Path, default=None,
                        help="read frames from a video file instead of a camera")
    parser.add_argument("--no-mirror", action="store_true",
                        help="do not mirror the frames (only for an already mirrored video)")
    parser.add_argument("--components", type=int, default=30,
                        help="number of eigenfaces M' (default 30)")
    parser.add_argument("--far", type=float, default=0.01,
                        help="target false accept rate of theta_class (default 0.01)")
    parser.add_argument("--face-map", action="store_true",
                        help="start with our face-map detector instead of YuNet")
    parser.add_argument("--no-window", action="store_true",
                        help="do not multiply the crops by the paper's Gaussian window")
    parser.add_argument("--headless", action="store_true",
                        help="no window: print one line per frame (for tests)")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="stop after this many frames")
    parser.add_argument("--log", type=Path, default=None, metavar="FILE",
                        help="write one line per frame to FILE (utf-8), also in the window")
    args = parser.parse_args(argv)
    if len(args.people) > 9:
        parser.error("at most 9 people (keys 1-9)")
    if args.components < 1 or not 0 <= args.far <= 1:
        parser.error("--components must be at least 1 and --far in [0, 1]")

    try:
        yunet = YuNet()
    except FileNotFoundError as error:
        print(f"eigenfaces-demo: {error}", file=sys.stderr)
        return 1
    background, _ = load_att_aligned_cached(detector=yunet)
    demo = Demo(background, yunet, args.people, args.components, args.far, args.face_map,
                use_window=not args.no_window)
    if args.from_photos:
        enrol_from_photos(demo)

    try:
        source = FrameSource(camera=args.camera, video=args.video, mirror=not args.no_mirror)
    except (CameraError, FileNotFoundError) as error:
        print(f"eigenfaces-demo: {error}", file=sys.stderr)
        return 1
    log = None
    try:
        if args.log is not None:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            log = args.log.open("w", encoding="utf-8")
        with source:
            if args.headless:
                run_headless(demo, source, args.max_frames, log)
            else:
                run_window(demo, source, args.max_frames, log)
    except CameraError as error:
        print(f"eigenfaces-demo: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        cv2.destroyAllWindows()
    finally:
        if log is not None:
            log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
