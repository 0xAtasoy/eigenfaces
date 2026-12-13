"""Live webcam demo: ``eigenfaces-demo``.

Recognises the people in front of the camera with Improved Eigenfaces and rejects strangers and
non-faces with the two thresholds of the paper. The pipeline for every frame:

1. locate the face (YuNet or our face map) and cut out an aligned 112 x 92 grey crop;
2. weighted-standardise the crop (zero window-weighted mean, unit weighted standard deviation)
   and multiply by the paper's Gaussian window, σ = (40, 30) pixels, centred on the face
   ("eliminating the background"; ``--no-window`` switches it off);
3. project the prepared crop into face space;
4. find the nearest enrolled image (cosine distance, 1-NN) and apply the thresholds:

- ``θ_class`` (distance to the nearest enrolled image) is calibrated at a target false accept
  rate (``--far``) on strangers: the aligned AT&T faces and the enrolled people mistaken for
  each other (impostors);
- ``θ_face`` (distance from face space) is 1.45 times the larger 99th percentile over the
  enrolled crops and the background AT&T faces.

Faces are located by YuNet (a helper that only finds faces) or by our own face-map detector
(distance from face space at every position, :mod:`eigenfaces.face_map`); key D switches.

People are enrolled live (keys 1-9 for the names given with ``--people``) or from their photos
in ``data/team`` (``--from-photos``). The live enrolment gives 10 guided instructions (look
straight, turn left, right, up, down, smile, closer, further, glasses off, straight again) and
keeps 4 crops for each (40 crops total), while also collecting room windows beside the face.

``--headless`` runs without a window and prints one line per frame, for tests with ``--video``;
``--log FILE`` writes the same lines to a file, also in the live window, so that a live test can
be evaluated afterwards.
"""

import argparse
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TextIO

import cv2
import numpy as np

from eigenfaces import config, hud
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
    threshold_at_far,
)
from eigenfaces.yunet import YuNet

DETECTOR_REGION = (32, 96, 16, 76)  # (y0, y1, x0, x1) inner face (eyes, nose, mouth) in 112 x 92
DETECTOR_WINDOW = (24, 22)  # (h, w) of the inner-face detector space
DETECTOR_COMPONENTS = 15  # eigenfaces of the inner-face detector
DETECTOR_DIFS_WEIGHT = 2.0  # weight of the Mahalanobis distance in face space (DIFS)
DETECTOR_MIN_CORR = 0.40  # minimum cosine similarity with the standardised mean face
DETECTOR_THRESHOLD_PERCENTILE = 80.0  # fallback percentile when no room space is available
MIN_STD_FLOOR = 0.04  # plain wall std floor
MIN_STD_SHARE = 0.45  # min_std = max(floor, share x median inner-face std of enrolled crops)
MIN_STD_NO_ENROLMENT = 0.06
ROOM_COMPONENTS = 20  # eigenvectors of the room space of our detector
ROOM_MIN_WINDOWS = 100  # fewer room windows: fall back to the face-only calibrated threshold
RECOG_MIN_STD_SHARE = 0.35  # recognizer rejects flatter crops as "Not a face"
SINGLE_PERSON_MIN_THETA_SHARE = 0.20  # floor on theta_class / t_stranger with 1 enrolled person
THETA_FACE_FACTOR = 1.45  # θ_face = factor x max 99th percentile ε of enrolled and AT&T faces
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
PANEL_WIDTH = 440
TRACKBAR_MAX = 1000
WINDOW = "eigenfaces-demo"
TRACKBAR = "theta x1000"


class EnrolStep(NamedTuple):
    """One instruction of the guided live enrolment."""

    text: str
    settle: float = ENROL_SETTLE_S
    changes_distance: bool = False  # not possible with the fixed guide box of our detector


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
    """Cut the inner face region of ``(n, 112, 92)`` crops and resize to ``DETECTOR_WINDOW``."""
    y0, y1, x0, x1 = DETECTOR_REGION
    h, w = DETECTOR_WINDOW
    sub = np.asarray(crops, dtype=np.float64)[:, y0:y1, x0:x1]
    small = [cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA) for c in sub]
    return np.stack(small).reshape(len(crops), -1)


def build_face_map_detector(
    background: np.ndarray,
    enrolled: dict[str, np.ndarray] | None = None,
    n_components: int = DETECTOR_COMPONENTS,
    room: np.ndarray | None = None,
) -> FaceMapDetector:
    """Build our inner-face DIFS + DFFS face-map detector from AT&T and enrolled crops.

    Only the inner face (:data:`DETECTOR_REGION`, eyes to mouth) is modelled, so room walls,
    hair and shoulders cannot distort the detector subspace. Every window is scored by
    normalised DFFS plus weighted Mahalanobis distance in face space (DIFS) with a side-lighting-
    invariant mean-face correlation gate.

    When ``room`` windows (random patches beside the face collected during enrolment) are
    provided, a second eigenspace of the room is added and the rejection threshold is calibrated
    between the enrolled faces and the room windows. Otherwise the threshold is calibrated from
    the training face scores so empty scenes still report "no face".

    Parameters
    ----------
    background : np.ndarray
        ``(n, 112, 92)`` aligned AT&T crops.
    enrolled : dict, optional
        ``{name: (m, 112, 92) crops}`` of the enrolled people.
    n_components : int
        Number of eigenfaces of the detector.
    room : np.ndarray, optional
        ``(m, h * w)`` standardised room windows (:func:`eigenfaces.face_map.room_windows`).

    Returns
    -------
    FaceMapDetector
        Ready-to-use multi-scale detector with a calibrated rejection threshold.
    """
    rows = [_small_crops(background)]
    enrolled_rows = [_small_crops(crops) for crops in (enrolled or {}).values() if len(crops)]
    stacked = np.vstack(enrolled_rows) if enrolled_rows else None
    if stacked is not None:
        rows.append(stacked)
        min_std = max(MIN_STD_FLOOR, MIN_STD_SHARE * float(np.median(stacked.std(axis=1))))
    else:
        min_std = MIN_STD_NO_ENROLMENT
    training = standardize(np.vstack(rows))
    k = min(n_components, len(training) - 1)
    full = fit_eigenfaces(training)
    model = full.truncate(k)
    rem_dims = max(1, training.shape[1] - k)
    rem_var = float(full.eigenvalues[k:].sum())
    rho = rem_var / rem_dims if rem_var > 0 else float(model.eigenvalues[-1]) * 0.5

    if room is not None and len(room) >= ROOM_MIN_WINDOWS and stacked is not None:
        space = fit_eigenfaces(room)
        space = space.truncate(min(ROOM_COMPONENTS, space.n_components))
        detector = FaceMapDetector(
            model,
            DETECTOR_WINDOW,
            min_std=min_std,
            room=space,
            difs_weight=DETECTOR_DIFS_WEIGHT,
            rho=rho,
            min_mean_corr=DETECTOR_MIN_CORR,
            crop_region=DETECTOR_REGION,
        )
        detector.calibrate(standardize(stacked), room)
        return detector

    detector = FaceMapDetector(
        model,
        DETECTOR_WINDOW,
        min_std=min_std,
        difs_weight=DETECTOR_DIFS_WEIGHT,
        rho=rho,
        min_mean_corr=DETECTOR_MIN_CORR,
        crop_region=DETECTOR_REGION,
    )
    train_scores = detector.score_rows(training)
    detector.threshold = float(np.percentile(train_scores, DETECTOR_THRESHOLD_PERCENTILE))
    return detector


def build_recognizer(
    enrolled: dict[str, np.ndarray],
    background: np.ndarray,
    n_components: int = 30,
    far: float = 0.01,
    window: bool = True,
) -> EigenfaceRecognizer | None:
    """Fit Improved Eigenfaces to the enrolled people and calibrate both thresholds.

    With ``window`` every crop (enrolled, background and query) is weighted-standardised and
    multiplied by the paper's Gaussian window σ = (40, 30) (:func:`gaussian_window`).

    ``θ_class`` accepts at most a share ``far`` of the strangers: the background faces and the
    enrolled people mistaken for each other (impostors); it is pulled towards the genuine
    distances of the enrolled people if the strangers are far away (see
    :meth:`EigenfaceRecognizer.calibrate`), with a safety floor when only one person is
    enrolled live so that nearly identical enrolment frames cannot collapse ``θ_class``.
    ``θ_face`` is 1.45 times the larger 99th percentile of the distance from face space over
    the enrolled crops and the background faces, preventing in-sample overfitting from
    rejecting real faces as "Not a face".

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
    recognizer.min_std = max(MIN_STD_FLOOR, RECOG_MIN_STD_SHARE * float(np.median(
        recognizer.row_std(X)
    )))
    recognizer.fit(X, y, background=background)
    strangers = recognizer.match(background)[1]
    impostors = recognizer.impostor_distances(X, y)
    genuine = recognizer.genuine_distances(X, y, gap=2)
    recognizer.calibrate([strangers, impostors], far, genuine=genuine)
    if len(people) == 1:
        t_stranger = threshold_at_far(strangers, far)
        if np.isfinite(t_stranger):
            recognizer.theta_class = max(
                recognizer.theta_class, SINGLE_PERSON_MIN_THETA_SHARE * t_stranger
            )
    dffs_enrolled = recognizer.model.distance_from_face_space(recognizer.prepare(X))
    dffs_background = recognizer.model.distance_from_face_space(recognizer.prepare(background))
    recognizer.theta_face = THETA_FACE_FACTOR * float(
        max(np.percentile(dffs_enrolled, 99), np.percentile(dffs_background, 99))
    )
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
        Score of our detector's window: ``ε`` (or DFFS+DIFS), or ``score² − ε_room²`` once it
        knows the room (NaN with YuNet).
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
        Current time in seconds; paces guided enrolment (tests pass a fake clock).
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

    @property
    def enrol_count(self) -> int:
        """Return number of crops kept so far in the current enrolment."""
        return len(self._enrol_crops)

    @property
    def enrol_step_index(self) -> int:
        """Return zero-based index of the current guided enrolment step."""
        return self._enrol_step

    @property
    def enrol_instruction(self) -> str:
        """Return what the person being enrolled should do now."""
        step = ENROL_STEPS[self._enrol_step]
        if step.changes_distance and self.use_face_map:  # face must stay inside the guide box
            step = ENROL_STEPS[0]
        return step.text

    @property
    def enrol_progress(self) -> tuple[int, int]:
        """Return ``(collected, target)`` crops for the active live enrolment."""
        return self.enrol_count, ENROL_CROPS

    # -- enrolment and models ---------------------------------------------------------------

    def add_person(self, name: str, crops: np.ndarray, room: Sequence[np.ndarray] = ()) -> None:
        """Enrol (or re-enrol) a person from crops, without rebuilding the models.

        ``room`` holds the room windows of the same frames (see :meth:`room_of`).
        """
        self.enrolled[name] = np.asarray(crops, dtype=np.float64)
        self.room[name] = np.vstack([
            np.empty((0, DETECTOR_WINDOW[0] * DETECTOR_WINDOW[1])),
            *room,
        ])
        print(f"enrolled {name}: {len(crops)} crops", flush=True)

    def room_of(self, grey: np.ndarray, face: Box) -> np.ndarray:
        """Cut random windows beside the face: what our detector must not mistake for a face."""
        return room_windows(
            grey, face, DETECTOR_WINDOW, self._rng, face_heights=None, crop_region=DETECTOR_REGION
        )

    def rebuild(self) -> None:
        """Rebuild the recognizer and our detector from the enrolled people."""
        self.recognizer = build_recognizer(self.enrolled, self.background, self.n_components,
                                           self.far, window=self.use_window)
        room = np.vstack(list(self.room.values())) if self.room else None
        self.face_map = build_face_map_detector(self.background, self.enrolled or None, room=room)
        self.builds += 1
        self.reset_tracking()

    def start_enrolment(self, key: int) -> None:
        """Start guided live enrolment for the person of key ``1-9``."""
        if not 1 <= key <= len(self.people):
            print(f"no person for key {key}; give names with --people", flush=True)
            return
        self.enrolling = self.people[key - 1]
        self.enrol_status = "Get ready"
        self._enrol_crops, self._enrol_room = [], []
        self._begin_enrol_step(0)
        self.reset_tracking()

    def _begin_enrol_step(self, index: int) -> None:
        """Advance to enrolment instruction ``index`` and allow settle time."""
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
            if result.box is not None:
                self._enrol_room.append(self.room_of(grey, result.box))
            self._next_crop_at = now + ENROL_INTERVAL_S
            if self.enrol_count % ENROL_PER_STEP == 0 and self.enrol_count < ENROL_CROPS:
                self._begin_enrol_step(self._enrol_step + 1)
        elif new_step:
            self.enrol_status = f"Get ready ... {self._next_crop_at - now:.1f} s"
        result.label = f"enrolling {name} {self.enrol_count}/{ENROL_CROPS}"
        if self.enrol_count == ENROL_CROPS and name is not None:
            self.enrolling = None
            self.add_person(name, np.stack(self._enrol_crops), self._enrol_room)
            self.rebuild()

    def reset(self) -> None:
        """Forget every enrolled person, room windows and tracking."""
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
            off_frame = (
                self.enrolling is not None
                and outside_fraction(landmarks, frame.shape) > ENROL_MAX_OUTSIDE
            )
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
        """Rebuild the crop as the model sees it (after weighted standardisation and window).

        The result is shown in the grey levels of the windowed crop.
        """
        rec = self.recognizer
        if rec is None or rec.model is None:
            return None
        rebuilt = rec.model.reconstruct(rec.model.project(rec.prepare(crop[None])))[0]
        flat = crop.ravel()
        if rec.standardize:
            if rec.window is None:
                rebuilt = rebuilt * flat.std() + flat.mean()
            else:
                weights = rec.window / rec.window.sum()
                mean = float(flat @ weights)
                std = float(np.sqrt(((flat - mean) ** 2) @ weights))
                rebuilt = rebuilt * std + mean * rec.window
        return np.clip(rebuilt.reshape(crop.shape), 0.0, 1.0)


# -- drawing ------------------------------------------------------------------------------------


def _enrol_status_color(status: str) -> tuple[int, int, int]:
    """Choose emerald for capturing, coral red for warnings, amber while waiting."""
    low = status.lower()
    if low.startswith("capturing"):
        return hud.GREEN
    if "no face" in low or "centre" in low or "close" in low:
        return hud.RED
    return hud.AMBER


def _label_color(result: FrameResult, demo: Demo) -> tuple[int, int, int]:
    """Emerald for known, coral red for Unknown, slate grey for Not a face, amber enrolling."""
    if demo.enrolling:
        return _enrol_status_color(demo.enrol_status)
    if result.guide:
        return hud.AMBER
    if result.label == UNKNOWN:
        return hud.RED
    if result.label == NOT_A_FACE or result.box is None:
        return hud.GREY
    return hud.GREEN


def draw_view(frame: np.ndarray, result: FrameResult, demo: Demo, fps: float) -> np.ndarray:
    """Camera view with modern corner-bracket box, guided enrolment banner and bottom HUD strip."""
    view = frame.copy()
    fh, fw = view.shape[:2]
    color = _label_color(result, demo)
    top_pad = 64 if demo.enrolling else 10

    if result.box is not None:
        x, y, bw, bh = (int(round(v)) for v in result.box)
        hud.draw_corners(view, result.box, color, thickness=3)
        if result.guide:
            eye_y = y + int(round(bh * config.TEMPLATE[0, 1] / config.CROP_SHAPE[0]))
            hud.draw_dashed_line(view, x + 8, x + bw - 8, eye_y, hud.AMBER, dash=8, gap=6)
            hud.draw_text(view, "EYES", (x + bw - 44, eye_y - 6), hud.AMBER, 0.42, 1, outline=True)
        if result.label:
            tw, th = hud.text_size(result.label, 0.58, 1, bold=True)
            pill_w = tw + 14 + 20
            pill_h = th + 12
            badge_y = (
                y - pill_h - 6
                if y - pill_h - 6 >= top_pad
                else min(max(top_pad, y + 8), fh - 50 - pill_h)
            )
            badge_x = max(10, min(x, fw - pill_w - 10))
            hud.draw_pill(
                view,
                result.label,
                (badge_x, badge_y),
                fill=hud.BG,
                text_color=hud.WHITE,
                border_color=color,
                dot_color=color,
                scale=0.58,
                thickness=1,
                pad_x=10,
                pad_y=6,
                bold=True,
            )
    elif not demo.enrolling:
        hud.draw_pill(
            view,
            "no face",
            (12, 12),
            fill=hud.BG,
            text_color=hud.MUTED,
            border_color=hud.BORDER,
            dot_color=hud.GREY,
            scale=0.55,
            thickness=1,
        )

    # Top translucent guided-enrolment banner (matching eigenfaces-capture)
    if demo.enrolling:
        got, total = demo.enrol_progress
        top_h = 56
        hud.blend_rect(view, 0, 0, fw, top_h, hud.BG, alpha=0.84)
        cv2.line(view, (0, top_h), (fw, top_h), hud.BORDER, 1)
        step_text = f"STEP {demo.enrol_step_index + 1}/{len(ENROL_STEPS)}"
        spw, _ = hud.draw_pill(
            view,
            step_text,
            (12, 10),
            fill=hud.CARD,
            text_color=hud.AMBER,
            border_color=hud.AMBER,
            scale=0.44,
            thickness=1,
            pad_x=8,
            pad_y=5,
        )
        counter = f"{got}/{total}"
        cw, _ = hud.text_size(counter, 0.54, 1, bold=True)
        hud.draw_text(view, counter, (fw - cw - 14, 29), hud.TEXT, 0.54, 1, bold=True)
        instr = demo.enrol_instruction
        avail_w = fw - (22 + spw) - cw - 28
        instr_scale = 0.54
        while instr_scale > 0.34 and hud.text_size(instr, instr_scale, 1, bold=True)[0] > avail_w:
            instr_scale -= 0.04
        hud.draw_text(view, instr, (22 + spw, 29), hud.WHITE, instr_scale, 1, bold=True)
        hud.draw_progress(view, 12, top_h - 12, fw - 24, 6, got / max(total, 1), hud.AMBER)

    # Bottom translucent HUD strip
    bar_h = 40
    bar_y = max(0, fh - bar_h)
    hud.blend_rect(view, 0, bar_y, fw, fh, hud.BG, alpha=0.82)
    cv2.line(view, (0, bar_y), (fw, bar_y), hud.BORDER, 1)

    det_color = hud.AMBER if demo.use_face_map else hud.ACCENT
    det_short = "Face Map" if demo.use_face_map else "YuNet"
    pw, _ = hud.draw_pill(
        view,
        det_short,
        (10, bar_y + 8),
        fill=hud.CARD,
        text_color=det_color,
        border_color=det_color,
        scale=0.46,
        thickness=1,
        pad_x=8,
        pad_y=5,
    )
    fps_text = f"{fps:.1f} FPS"
    fps_x = 18 + pw
    hud.draw_text(view, fps_text, (fps_x, bar_y + 25), hud.MUTED, 0.46, 1)
    fps_w, _ = hud.text_size(fps_text, 0.46, 1)
    right_min_x = fps_x + fps_w + 16

    if demo.enrolling:
        st = demo.enrol_status or "Get ready"
        st_color = _enrol_status_color(st)
        sw, _ = hud.text_size(st, 0.44, 1)
        pill_w = sw + 14 + 16
        hud.draw_pill(
            view,
            st,
            (max(right_min_x, fw - pill_w - 10), bar_y + 8),
            fill=hud.CARD,
            text_color=hud.WHITE,
            border_color=st_color,
            dot_color=st_color,
            scale=0.44,
            thickness=1,
            pad_x=8,
            pad_y=5,
        )
    elif result.guide:
        first = demo.people[0] if demo.people else "person 1"
        hint = f"Eyes on line, press 1 ({first})"
        tw, _ = hud.text_size(hint, 0.44, 1)
        hud.draw_text(view, hint, (max(right_min_x, fw - tw - 14), bar_y + 25), hud.AMBER, 0.44, 1)
    else:
        hint = "D: detector   1-9: enrol   Q: quit"
        tw, _ = hud.text_size(hint, 0.42, 1)
        if fw - tw - 14 > right_min_x:
            hud.draw_text(view, hint, (fw - tw - 14, bar_y + 25), hud.MUTED, 0.42, 1)
    return view


def _clip_text(text: str, max_chars: int) -> str:
    """Truncate text with an ellipsis when it exceeds ``max_chars``."""
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def draw_panel(result: FrameResult, demo: Demo, height: int) -> np.ndarray:
    """Modern dark-slate side dashboard: crops, live distance gauges, per-person bars and keys."""
    height = max(height, 1)
    panel = np.full((height, PANEL_WIDTH, 3), hud.BG, dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, height), hud.BORDER, 1)
    compact = height < 450

    # 1. Header bar
    hud.draw_text(panel, "EIGENFACES LIVE", (14, 24), hud.TEXT, 0.56, 1, bold=True)
    det_color = hud.AMBER if demo.use_face_map else hud.ACCENT
    det_badge = "FACE MAP (OURS)" if demo.use_face_map else "YUNET (HELPER)"
    bw, _ = hud.text_size(det_badge, 0.40, 1)
    hud.draw_pill(
        panel,
        det_badge,
        (PANEL_WIDTH - bw - 28, 7),
        fill=hud.CARD,
        text_color=det_color,
        border_color=det_color,
        scale=0.40,
        thickness=1,
        pad_x=8,
        pad_y=5,
    )
    cv2.line(panel, (12, 35), (PANEL_WIDTH - 12, 35), hud.BORDER, 1)
    if height < 240:
        return panel

    # 2. Card 1 — Input crop vs Face-space reconstruction
    scale = 1.44 if height >= 660 else (1.28 if height >= 580 else (0.72 if compact else 1.04))
    crop_w = int(round(config.CROP_SHAPE[1] * scale))
    crop_h = int(round(config.CROP_SHAPE[0] * scale))
    card1_top = 42
    card1_bot = card1_top + crop_h + (28 if compact else 34)
    hud.draw_card(panel, 12, card1_top, PANEL_WIDTH - 12, card1_bot)

    left_x = 46 if compact else (26 if scale >= 1.4 else 36)
    right_x = PANEL_WIDTH - left_x - crop_w
    img_y = card1_top + (22 if compact else 25)
    for caption, cx in (("INPUT CROP", left_x), ("REBUILT", right_x)):
        tw, _ = hud.text_size(caption, 0.40, 1)
        hud.draw_text(panel, caption, (cx + (crop_w - tw) // 2, card1_top + 16), hud.MUTED, 0.40, 1)
    hud.paste_grey_card(panel, result.crop, left_x, img_y, crop_w, crop_h, placeholder="no face")
    rebuilt_ph = "no model" if demo.recognizer is None else "-"
    hud.paste_grey_card(
        panel, result.reconstruction, right_x, img_y, crop_w, crop_h, placeholder=rebuilt_ph
    )
    arrow_y = img_y + crop_h // 2
    gap_left = left_x + crop_w + 14
    gap_right = right_x - 14
    cv2.arrowedLine(
        panel, (gap_left, arrow_y), (gap_right, arrow_y), hud.MUTED, 2, cv2.LINE_AA, tipLength=0.16
    )
    if gap_right - gap_left >= 70:
        pw_txt, _ = hud.text_size("face space", 0.36, 1)
        mid_x = (gap_left + gap_right - pw_txt) // 2
        hud.draw_text(panel, "face space", (mid_x, arrow_y - 12), hud.MUTED, 0.36, 1)

    # 3. Card 3 (anchored at bottom) — Enrolled roster & shortcut chips
    footer_h = 74 if compact else 104
    card3_top = height - footer_h - 8
    card3_bot = height - 8
    hud.draw_card(panel, 12, card3_top, PANEL_WIDTH - 12, card3_bot)
    roster = ", ".join(f"{n} ({len(c)})" for n, c in demo.enrolled.items()) or "nobody yet"
    hud.draw_text(panel, _clip_text(f"Enrolled: {roster}", 48), (22, card3_top + 19), hud.TEXT,
                  0.43, 1)
    cv2.line(panel, (22, card3_top + 26), (PANEL_WIDTH - 22, card3_top + 26), hud.BORDER, 1)
    keys_hint = ", ".join(f"{i}:{n}" for i, n in enumerate(demo.people, start=1)) or "--people"
    if compact:
        nx = hud.draw_key_chip(panel, "1-9", "Enrol", 22, card3_top + 32)
        nx = hud.draw_key_chip(panel, "D", "Detector", nx, card3_top + 32)
        nx = hud.draw_key_chip(panel, "R", "Reset", nx, card3_top + 32)
        hud.draw_key_chip(panel, "Q", "Quit", nx, card3_top + 32)
        nx = hud.draw_key_chip(panel, "[ ]", "Theta_f", 22, card3_top + 53)
        hud.draw_key_chip(panel, "P", "Screenshot", nx, card3_top + 53)
    else:
        hud.draw_key_chip(panel, "1-9", _clip_text(f"Enrol ({keys_hint})", 38), 22, card3_top + 34)
        nx = hud.draw_key_chip(panel, "D", "Detector", 22, card3_top + 57)
        nx = hud.draw_key_chip(panel, "R", "Reset", nx, card3_top + 57)
        hud.draw_key_chip(panel, "[ ]", "Theta_f", nx, card3_top + 57)
        nx = hud.draw_key_chip(panel, "P", "Screenshot", 22, card3_top + 80)
        hud.draw_key_chip(panel, "Q", "Quit", nx, card3_top + 80)

    # 4. Card 2 (middle) — Status, live distance & DFFS gauges, per-person bars
    card2_top = card1_bot + 8
    card2_bot = card3_top - 8
    if card2_bot - card2_top < 40:
        return panel
    hud.draw_card(panel, 12, card2_top, PANEL_WIDTH - 12, card2_bot)

    rec, pred = demo.recognizer, result.prediction
    status_color = _label_color(result, demo)
    if demo.enrolling:
        status_text = f"ENROLLING {demo.enrolling.upper()}"
    elif result.box is None:
        status_text = "NO FACE"
    elif result.label:
        status_text = result.label.upper()
    else:
        status_text = "READY"
    hud.draw_pill(
        panel,
        _clip_text(status_text, 22),
        (22, card2_top + 8),
        fill=hud.BG,
        text_color=hud.WHITE,
        border_color=status_color,
        dot_color=status_color,
        scale=0.44,
        thickness=1,
        pad_x=8,
        pad_y=4,
    )
    if demo.enrolling:
        got, total = demo.enrol_progress
        map_info = f"step {demo.enrol_step_index + 1}/{len(ENROL_STEPS)}  ({got}/{total})"
    elif result.guide:
        map_info = "guide box"
    elif not np.isnan(result.eps_map):
        if getattr(demo.face_map, "room", None) is not None:
            map_info = f"map {result.eps_map:.1f}/{demo.face_map.threshold:.1f}"
        else:
            map_info = f"map eps {result.eps_map:.2f}/{demo.face_map.threshold:.1f}"
    elif pred is not None:
        map_info = f"nearest: {pred.nearest}"
    else:
        map_info = "awaiting face"
    mw, _ = hud.text_size(map_info, 0.42, 1)
    hud.draw_text(panel, map_info, (PANEL_WIDTH - 22 - mw, card2_top + 22), hud.MUTED, 0.42, 1)

    bar_x, bar_w = 22, PANEL_WIDTH - 44
    y = card2_top + (38 if compact else 44)

    if demo.enrolling:
        got, total = demo.enrol_progress
        st_color = _enrol_status_color(demo.enrol_status)
        hud.draw_text(panel, _clip_text(demo.enrol_instruction, 46), (bar_x, y + 6), hud.TEXT,
                      0.44, 1)
        hud.draw_progress(panel, bar_x, y + 16, bar_w, 12, got / max(total, 1), hud.AMBER)
        if y + 46 <= card2_bot:
            hud.draw_text(panel, _clip_text(demo.enrol_status, 48), (bar_x, y + 44), st_color,
                          0.42, 1)
    elif rec is None:
        hud.draw_text(panel, "Nobody enrolled yet.", (bar_x, y + 10), hud.TEXT, 0.46, 1)
        if y + 36 <= card2_bot:
            hud.draw_text(panel, "Press 1-9 to enrol live, or start with", (bar_x, y + 32),
                          hud.MUTED, 0.42, 1)
        if y + 52 <= card2_bot:
            hud.draw_text(panel, "--from-photos to load data/team.", (bar_x, y + 50),
                          hud.MUTED, 0.42, 1)
    else:
        step_g = 28 if compact else 32
        bar_h = 8 if compact else 10
        # Gauge 1: Class distance (eps_k vs theta_class)
        d_val = pred.distance if pred is not None else None
        near_c = d_val is not None and d_val < rec.theta_class
        c_color = hud.GREEN if near_c else (hud.RED if d_val is not None else hud.MUTED)
        d_cur = f"{d_val:.3f}" if d_val is not None else "-"
        d_str = f"{d_cur} / {rec.theta_class:.3f}"
        hud.draw_text(panel, "Class dist (eps_k)", (bar_x, y + 4), hud.MUTED, 0.42, 1)
        dw, _ = hud.text_size(d_str, 0.42, 1)
        hud.draw_text(panel, d_str, (bar_x + bar_w - dw, y + 4), c_color, 0.42, 1)
        d_limit = max(rec.theta_class * 2.2, 0.35, (d_val or 0.0) * 1.1)
        hud.draw_gauge(panel, bar_x, y + 10, bar_w, bar_h, d_val, d_limit, rec.theta_class,
                       c_color)
        y += step_g

        # Gauge 2: Distance from face space (DFFS vs theta_face)
        if y + 20 <= card2_bot:
            f_val = pred.dffs if pred is not None else None
            near_f = f_val is not None and f_val < rec.theta_face
            f_color = hud.GREEN if near_f else (hud.GREY if f_val is not None else hud.MUTED)
            f_cur = "flat" if (f_val is not None and np.isposinf(f_val)) else (
                f"{f_val:.1f}" if f_val is not None else "-"
            )
            f_str = f"{f_cur} / {rec.theta_face:.1f}"
            hud.draw_text(panel, "Face space (DFFS)", (bar_x, y + 4), hud.MUTED, 0.42, 1)
            fw_txt, _ = hud.text_size(f_str, 0.42, 1)
            hud.draw_text(panel, f_str, (bar_x + bar_w - fw_txt, y + 4), f_color, 0.42, 1)
            f_limit = max(rec.theta_face * 1.6, 60.0)
            hud.draw_gauge(panel, bar_x, y + 10, bar_w, bar_h, f_val, f_limit, rec.theta_face,
                           f_color)
            y += step_g - 2

        # Per-person live distance bars (fits cleanly inside remaining card height)
        if result.per_person and y + 22 <= card2_bot:
            cv2.line(panel, (bar_x, y), (bar_x + bar_w, y), hud.BORDER, 1)
            y += 14
            name_w, val_w = 88, 48
            mini_x = bar_x + name_w
            mini_w = bar_w - name_w - val_w - 6
            for person, dist in sorted(result.per_person.items(), key=lambda kv: kv[1]):
                if y + 8 > card2_bot:
                    break
                is_best = pred is not None and person == pred.nearest
                p_color = hud.GREEN if dist < rec.theta_class else hud.MUTED
                hud.draw_text(
                    panel,
                    _clip_text(person, 11),
                    (bar_x, y + 2),
                    hud.TEXT if is_best else hud.MUTED,
                    0.42,
                    1,
                )
                hud.draw_gauge(panel, mini_x, y - 6, mini_w, 8, dist, d_limit, rec.theta_class,
                               p_color)
                v_str = f"{dist:.3f}"
                vw, _ = hud.text_size(v_str, 0.40, 1)
                hud.draw_text(panel, v_str, (bar_x + bar_w - vw, y + 2), p_color, 0.40, 1)
                y += 18

        # Subtle model summary footer inside Card 2 when vertical room permits (e.g. 720p)
        if card2_bot - y >= 26 and rec.model is not None:
            win_lbl = "window on" if demo.use_window else "window off"
            room_lbl = " | room" if getattr(demo.face_map, "room", None) is not None else ""
            meta = f"M' = {rec.model.n_components} | {rec.metric} | {win_lbl}{room_lbl}"
            hud.draw_text(panel, meta, (bar_x, card2_bot - 10), hud.MUTED, 0.38, 1)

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
        crops, paths = (
            load_person_photos(folder, demo.yunet) if folder.is_dir() else (np.empty(0), [])
        )
        if len(crops):
            room_batches = []
            for path in paths:
                frame = read_image(path)
                faces = demo.yunet.detect(frame)
                if faces:
                    room_batches.append(demo.room_of(frame, faces[0].box))
            demo.add_person(name, crops, room_batches)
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
