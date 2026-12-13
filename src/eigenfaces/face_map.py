"""Face detection with the face map: distance from face space at every image position.

Turk & Pentland (1991, Eq. 10-15) compute the distance from face space ``ε`` (Eq. 9) for the
window at every position ``(x, y)`` of a scene ``I``. The window ``Γ`` with its top-left corner
at ``(x, y)`` gives ``Φ = Γ − Ψ`` and the weights ``ω_i = u_iᵀ Φ``. Because ``Φ_f`` is the
orthogonal projection of ``Φ`` onto face space, Pythagoras gives

``ε² = ‖Φ − Φ_f‖² = ΦᵀΦ − Φ_fᵀΦ_f = ΦᵀΦ − Σ_i ω_i²``.

Every term is a correlation ``⊗`` of the scene with a fixed kernel (``1``, ``Ψ``, ``u_i``), and
all correlations together are computed with FFTs:

``ε² = (I² ⊗ 1) − 2 (I ⊗ Ψ) + ΨᵀΨ − Σ_i [(I ⊗ u_i) − Ψᵀ u_i]²``   (Eq. 15, corrected).

The paper prints Eq. 15 with a plus sign and without the square of the last sum;
:func:`face_map_printed` implements that version, for demonstration only.

All face maps here return ``ε²`` with shape ``(H − h + 1, W − w + 1)`` for an ``(H, W)`` scene and
an ``(h, w)`` window; entry ``[y, x]`` belongs to the window with top-left corner ``(y, x)``.
Written with NumPy; :func:`scipy.signal.fftconvolve` is used as a general FFT convolution and
OpenCV only to resize frames in :class:`FaceMapDetector`.
"""

from collections.abc import Iterator, Sequence

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import fftconvolve

from eigenfaces import config
from eigenfaces.align import standardize, to_grey
from eigenfaces.eigenfaces import EigenfaceModel

Box = tuple[float, float, float, float]  # (x, y, w, h) in pixels

FACE_HEIGHTS = (150, 180, 215, 255, 300, 355, 420, 480)  # default fixed face heights, frame px
ROOM_MAX_IOU = 0.2  # a window that overlaps the face more than this is not "room"
ROOM_MIN_STD = 0.03  # flatter windows are skipped by the detector anyway

_CHUNK = 512  # windows per batch in the brute-force references (limits memory)
_ZERO_SUM_TOL = 1e-6  # |sum| of Ψ̃ or u_i (per pixel) above which a model is not standardised
_DEFAULT_HEIGHT_RATIOS: tuple[float, ...] = tuple(
    float(r) for r in np.geomspace(0.24, 0.90, 10)
)


def correlate_valid(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Correlation ``image ⊗ kernel`` at every position where the kernel fits, via FFT.

    ``(image ⊗ kernel)[y, x] = Σ_{r, c} image[y + r, x + c] · kernel[r, c]``. A correlation is a
    convolution with the kernel flipped in both directions.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W)`` image.
    kernel : np.ndarray
        ``(h, w)`` kernel, or ``(k, h, w)`` stack of kernels (correlated in one FFT pass).

    Returns
    -------
    np.ndarray
        ``(H − h + 1, W − w + 1)``, or ``(k, H − h + 1, W − w + 1)`` for a stack of kernels.
    """
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    flipped = kernel[..., ::-1, ::-1]
    if kernel.ndim == 2:
        return fftconvolve(image, flipped, mode="valid")
    return fftconvolve(image[None], flipped, mode="valid", axes=(-2, -1))


def box_sum(image: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Sum of every ``(h, w)`` window (``image ⊗ 1``), from an integral image.

    Parameters
    ----------
    image : np.ndarray
        ``(H, W)`` image.
    window : tuple of int
        ``(h, w)`` window size.

    Returns
    -------
    np.ndarray
        ``(H − h + 1, W − w + 1)`` window sums.
    """
    h, w = window
    image = np.asarray(image, dtype=np.float64)
    integral = np.zeros((image.shape[0] + 1, image.shape[1] + 1))
    integral[1:, 1:] = image.cumsum(axis=0).cumsum(axis=1)
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def face_map_brute(
    scene: np.ndarray,
    model: EigenfaceModel,
    window: tuple[int, int],
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Face map by Eq. 9 for every window, one window at a time: the slow reference.

    Parameters
    ----------
    scene : np.ndarray
        ``(H, W)`` grey image.
    model : EigenfaceModel
        Face space of ``(h, w)`` images (``D = h · w``).
    window : tuple of int
        ``(h, w)`` window size.
    positions : np.ndarray, optional
        ``(p, 2)`` top-left corners ``(row, col)`` to evaluate; all windows by default.

    Returns
    -------
    np.ndarray
        ``ε²`` as an ``(H − h + 1, W − w + 1)`` map, or ``(p,)`` for the given positions.
    """
    scene = _as_scene(scene, window, model)
    rows, cols, shape = _positions(scene, window, positions)
    eps2 = np.empty(len(rows))
    for chunk, batch in _windows_at(scene, window, rows, cols):
        eps2[chunk] = model.distance_from_face_space(batch) ** 2
    return eps2.reshape(shape)


def face_map_fast(scene: np.ndarray, model: EigenfaceModel, window: tuple[int, int]) -> np.ndarray:
    """Face map by the corrected Eq. 15, with FFT correlations.

    ``ε² = (I² ⊗ 1) − 2 (I ⊗ Ψ) + ΨᵀΨ − Σ_i [(I ⊗ u_i) − Ψᵀ u_i]²``

    The first three terms are ``ΦᵀΦ = ΓᵀΓ − 2 ΓᵀΨ + ΨᵀΨ`` for every window, the bracket is the
    weight ``ω_i = u_iᵀΓ − u_iᵀΨ``. Tiny negative values from rounding are set to 0.

    Parameters
    ----------
    scene : np.ndarray
        ``(H, W)`` grey image.
    model : EigenfaceModel
        Face space of ``(h, w)`` images.
    window : tuple of int
        ``(h, w)`` window size.

    Returns
    -------
    np.ndarray
        ``(H − h + 1, W − w + 1)`` map of ``ε²``.
    """
    scene = _as_scene(scene, window, model)
    i_psi, i_u = _correlations(scene, model, window)
    psi = model.mean
    weights = i_u - (psi @ model.components)[:, None, None]  # ω_i = (I ⊗ u_i) − Ψᵀu_i
    eps2 = box_sum(scene**2, window) - 2 * i_psi + psi @ psi - np.sum(weights**2, axis=0)
    return np.maximum(eps2, 0.0)


def face_map_printed(
    scene: np.ndarray, model: EigenfaceModel, window: tuple[int, int]
) -> np.ndarray:
    """Face map by Eq. 15 exactly as printed in the paper — WRONG, for demonstration only.

    ``ε² = (I² ⊗ 1) − 2 (I ⊗ Ψ) + ΨᵀΨ + Σ_i [(I ⊗ u_i) − Ψᵀ u_i]``

    (plus instead of minus, and the weights are not squared). Compare :func:`face_map_fast`.

    Parameters
    ----------
    scene : np.ndarray
        ``(H, W)`` grey image.
    model : EigenfaceModel
        Face space of ``(h, w)`` images.
    window : tuple of int
        ``(h, w)`` window size.

    Returns
    -------
    np.ndarray
        ``(H − h + 1, W − w + 1)`` map of the printed "``ε²``" (it can be negative).
    """
    scene = _as_scene(scene, window, model)
    i_psi, i_u = _correlations(scene, model, window)
    psi = model.mean
    weights = i_u - (psi @ model.components)[:, None, None]
    return box_sum(scene**2, window) - 2 * i_psi + psi @ psi + np.sum(weights, axis=0)


def face_map_normalized(
    scene: np.ndarray,
    model: EigenfaceModel,
    window: tuple[int, int],
    min_std: float = 1e-6,
) -> np.ndarray:
    """Face map of standardised windows (zero mean, unit standard deviation), via FFT.

    Every window ``Γ`` is replaced by ``Γ̃ = (Γ − m) / s`` with its own mean ``m`` and standard
    deviation ``s`` (from two box filters). The model must be trained on standardised faces, so
    that ``Ψ̃`` and every ``u_i`` sum to zero; then ``Γ̃ᵀΓ̃ = n = h · w``,
    ``Γ̃ᵀΨ̃ = (I ⊗ Ψ̃) / s`` and ``u_iᵀΓ̃ = (I ⊗ u_i) / s`` (the mean ``m`` drops out), so

    ``ε² = n − 2 (I ⊗ Ψ̃) / s + Ψ̃ᵀΨ̃ − Σ_i [(I ⊗ u_i) / s − Ψ̃ᵀ u_i]²``.

    Parameters
    ----------
    scene : np.ndarray
        ``(H, W)`` grey image.
    model : EigenfaceModel
        Face space trained on standardised ``(h, w)`` faces (see
        :func:`eigenfaces.align.standardize`).
    window : tuple of int
        ``(h, w)`` window size.
    min_std : float
        Windows with ``s < min_std`` (flat) get ``ε² = inf``.

    Returns
    -------
    np.ndarray
        ``(H − h + 1, W − w + 1)`` map of ``ε²``.
    """
    scene = _as_scene(scene, window, model)
    _check_standardised(model)
    n = window[0] * window[1]
    mean = box_sum(scene, window) / n
    var = box_sum(scene**2, window) / n - mean**2
    std = np.sqrt(np.maximum(var, 0.0))
    flat = std < min_std
    s = np.where(flat, 1.0, std)
    i_psi, i_u = _correlations(scene, model, window)
    psi = model.mean
    weights = i_u / s - (psi @ model.components)[:, None, None]
    eps2 = n - 2 * i_psi / s + psi @ psi - np.sum(weights**2, axis=0)
    eps2 = np.maximum(eps2, 0.0)
    eps2[flat] = np.inf
    return eps2


def face_map_normalized_brute(
    scene: np.ndarray,
    model: EigenfaceModel,
    window: tuple[int, int],
    positions: np.ndarray,
    min_std: float = 1e-6,
) -> np.ndarray:
    """Standardise each window explicitly and apply Eq. 9: the reference for the normalised map.

    Parameters
    ----------
    scene : np.ndarray
        ``(H, W)`` grey image.
    model : EigenfaceModel
        Face space trained on standardised ``(h, w)`` faces.
    window : tuple of int
        ``(h, w)`` window size.
    positions : np.ndarray
        ``(p, 2)`` top-left corners ``(row, col)`` to evaluate.
    min_std : float
        Windows with a smaller standard deviation get ``ε² = inf``.

    Returns
    -------
    np.ndarray
        ``(p,)`` values of ``ε²``.
    """
    scene = _as_scene(scene, window, model)
    rows, cols, shape = _positions(scene, window, positions)
    eps2 = np.empty(len(rows))
    for chunk, batch in _windows_at(scene, window, rows, cols):
        eps2[chunk] = model.distance_from_face_space(standardize(batch)) ** 2
        eps2[chunk][batch.std(axis=1) < min_std] = np.inf
    return eps2.reshape(shape)


def best_location(face_map: np.ndarray) -> tuple[int, int]:
    """Return the ``(row, col)`` of the smallest value of a face map (the most face-like window).

    Parameters
    ----------
    face_map : np.ndarray
        2-D map of ``ε²`` (or ``ε``).

    Returns
    -------
    tuple of int
        Top-left corner ``(row, col)`` of the best window.
    """
    row, col = np.unravel_index(np.argmin(face_map), face_map.shape)
    return int(row), int(col)


def box_iou(a: Box, b: Box) -> float:
    """Return intersection over union of two ``(x, y, w, h)`` boxes, in [0, 1]."""
    w = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - w * h
    return w * h / union if union > 0 else 0.0


def room_windows(
    grey: np.ndarray,
    face: Box,
    window: tuple[int, int],
    rng: np.random.Generator,
    per_height: int = 6,
    face_heights: Sequence[float] | None = FACE_HEIGHTS,
    crop_region: tuple[int, int, int, int] | None = None,
    crop_shape: tuple[int, int] = config.CROP_SHAPE,
) -> np.ndarray:
    """Cut random windows of a frame that do NOT show the face: examples of the room.

    They are cut at the sizes :class:`FaceMapDetector` searches, so they are the windows that it
    could mistake for a face. Parts of the face count as room too: an eye is not a face.

    Parameters
    ----------
    grey : np.ndarray
        ``(H, W)`` frame with one face.
    face : tuple of float
        ``(x, y, w, h)`` of the face; windows with an IoU above 0.2 with it are left out.
    window : tuple of int
        ``(h, w)`` window size of the detector.
    rng : np.random.Generator
        Random positions.
    per_height : int
        Windows tried for every face height.
    face_heights : sequence of float, optional
        Full-crop face heights in frame pixels. When ``None``, uses resolution-proportional
        heights matching :class:`FaceMapDetector`.
    crop_region : tuple of int, optional
        ``(y0, y1, x0, x1)`` inner-face slice inside ``crop_shape`` if the detector uses one.
    crop_shape : tuple of int
        Full face crop ``(height, width)`` layout.

    Returns
    -------
    np.ndarray
        ``(n, h * w)`` standardised windows as rows.
    """
    frame = to_grey(grey)
    h, w = window
    height, width = frame.shape
    heights = (
        tuple(height * r for r in _DEFAULT_HEIGHT_RATIOS)
        if face_heights is None
        else face_heights
    )
    height_share = (
        (crop_region[1] - crop_region[0]) / crop_shape[0]
        if crop_region is not None
        else 1.0
    )
    rows = []
    for face_height in heights:
        scale = h / (face_height * height_share)
        small = _resize(frame, (round(width * scale), round(height * scale)))
        if small.shape[0] < h or small.shape[1] < w:
            continue
        for _ in range(per_height):
            r = int(rng.integers(small.shape[0] - h + 1))
            c = int(rng.integers(small.shape[1] - w + 1))
            box = (c / scale, r / scale, w / scale, h / scale)
            patch = small[r:r + h, c:c + w]
            if box_iou(box, face) <= ROOM_MAX_IOU and patch.std() >= ROOM_MIN_STD:
                rows.append(patch.ravel())
    return standardize(np.stack(rows)) if rows else np.empty((0, h * w))


class FaceMapDetector:
    """Multi-scale face detector: the window-normalised face map at several face sizes.

    For every expected face height the frame is resized so that a face of that height fits the
    face-space window; the smallest face-space score over all positions and sizes wins.

    In its basic form the score is the normalised distance from face space ``ε`` (DFFS). Four
    optional NumPy-only extensions can be combined in the same FFT pipeline:

    - **Room space** (``room``, our extension, not in the paper): a second eigenspace built from
      windows of the room (:func:`room_windows`). The score becomes ``score² − ε_room²``, so a
      window must be near face space AND far from the room space.
    - **DIFS + DFFS** (Moghaddam & Pentland, 1997): add the Mahalanobis distance *in* face
      space, ``difs_weight * ρ * Σ ω_i² / λ_i``, penalising non-face weights inside the subspace.
    - **Side-lighting-invariant mean-face correlation** (``min_mean_corr``): require positive
      cosine similarity with ``Ψ̃`` after projecting out the horizontal ramp ``g_x`` (while
      rejecting smooth wall gradients whose energy is mostly a linear ramp).
    - **Inner-face crop region** (``crop_region``): slide a tighter face-only window (eyes,
      nose, mouth, without hair or walls) and expand the winning box back to ``crop_shape``.

    Parameters
    ----------
    model : EigenfaceModel
        Face space trained on standardised faces of the window size.
    window : tuple of int
        ``(h, w)`` size of the face-space images, e.g. ``(24, 22)`` or ``(28, 23)``.
    face_heights : sequence of float, optional
        Full-crop face heights in frame pixels to search. When ``None`` (default), heights are
        chosen proportionally to the frame height via ``height_ratios``, so the detector adapts
        to any camera or video resolution.
    threshold : float
        :meth:`detect` returns ``None`` if the best score is larger.
    min_std : float
        Windows with a smaller standard deviation (flat, e.g. a white wall) are skipped.
    min_prior_share : float
        With a prior map, windows whose central region has a smaller mean prior are skipped.
    room : EigenfaceModel, optional
        Eigenspace of standardised room windows of the same size.
    height_ratios : sequence of float
        Full-crop heights as fractions of the frame height, used when ``face_heights`` is None.
    difs_weight : float
        Weight of the Mahalanobis distance in face space (0 keeps pure DFFS).
    rho : float, optional
        Average residual variance per orthogonal dimension outside the subspace (used when
        ``difs_weight > 0``; defaults to half of the smallest kept eigenvalue).
    min_mean_corr : float
        Windows with cosine similarity to ``Ψ̃`` below this value are skipped (``-1`` disables).
    crop_region : tuple of int, optional
        ``(y0, y1, x0, x1)`` slice inside ``crop_shape`` that ``model`` was trained on. When
        set, detected inner windows are expanded back to full ``crop_shape`` boxes.
    crop_shape : tuple of int
        ``(height, width)`` of the full face crop layout (default ``config.CROP_SHAPE``).
    """

    def __init__(
        self,
        model: EigenfaceModel,
        window: tuple[int, int],
        face_heights: Sequence[float] | None = None,
        threshold: float = np.inf,
        min_std: float = 0.03,
        min_prior_share: float = 0.25,
        room: EigenfaceModel | None = None,
        height_ratios: Sequence[float] = _DEFAULT_HEIGHT_RATIOS,
        difs_weight: float = 0.0,
        rho: float | None = None,
        min_mean_corr: float = -1.0,
        crop_region: tuple[int, int, int, int] | None = None,
        crop_shape: tuple[int, int] = config.CROP_SHAPE,
    ) -> None:
        h, w = (int(v) for v in window)
        if model.mean.shape != (h * w,):
            raise ValueError(f"model has {model.mean.size} pixels, window {h} x {w} has {h * w}")
        _check_standardised(model)
        if room is not None:
            if room.mean.shape != model.mean.shape:
                raise ValueError(f"room model has {room.mean.size} pixels, expected {h * w}")
            _check_standardised(room)
        self.model = model
        self.room = room
        self.window = (h, w)
        self.face_heights = (
            None if face_heights is None else tuple(float(fh) for fh in face_heights)
        )
        self.height_ratios = tuple(float(r) for r in height_ratios)
        self.threshold = float(threshold)
        self.min_std = float(min_std)
        self.min_prior_share = float(min_prior_share)
        self.difs_weight = float(difs_weight)
        if rho is None:
            fallback = float(model.eigenvalues[-1]) * 0.5 if len(model.eigenvalues) else 1.0
            self.rho = fallback
        else:
            self.rho = float(rho)
        self.min_mean_corr = float(min_mean_corr)
        self.crop_shape = (int(crop_shape[0]), int(crop_shape[1]))
        if crop_region is None:
            self.crop_region = (0, self.crop_shape[0], 0, self.crop_shape[1])
        else:
            y0, y1, x0, x1 = (int(v) for v in crop_region)
            if not (0 <= y0 < y1 <= self.crop_shape[0] and 0 <= x0 < x1 <= self.crop_shape[1]):
                raise ValueError(f"crop_region {crop_region} outside crop_shape {self.crop_shape}")
            self.crop_region = (y0, y1, x0, x1)
        # Unit-norm zero-mean horizontal ramp for side-lighting-invariant mean-face correlation
        ramp = np.tile(np.linspace(-1.0, 1.0, w), (h, 1)) if w > 1 else np.zeros((h, w))
        ramp = ramp - ramp.mean()
        ramp_norm = float(np.linalg.norm(ramp))
        self._gx: np.ndarray = (ramp / ramp_norm).ravel() if ramp_norm > 0 else np.zeros(h * w)
        self._psi_gx: float = float(model.mean @ self._gx)
        self._psi_norm: float = float(np.linalg.norm(model.mean))
        self._psi_dot_u: np.ndarray = model.mean @ model.components
        self._psi2: float = float(model.mean @ model.mean)
        self._kernels: np.ndarray = np.concatenate(
            [model.mean[None], model.components.T, self._gx[None]]
        ).reshape(-1, h, w)
        self._kernels_flip_f32: np.ndarray = np.ascontiguousarray(
            self._kernels[..., ::-1, ::-1], dtype=np.float32
        )
        self._gate_kernels_flip_f32: np.ndarray = np.ascontiguousarray(
            np.stack([model.mean, self._gx]).reshape(2, h, w)[..., ::-1, ::-1], dtype=np.float32
        )

    def score_rows(self, rows: np.ndarray) -> np.ndarray:
        """Return the detector score for standardised ``(n, h * w)`` windows.

        Matches :meth:`scan` exactly: ``sqrt(score²)`` without a room model, or
        ``score² − ε_room²`` with a room model.
        """
        rows = np.atleast_2d(np.asarray(rows, dtype=np.float64))
        score2 = self.model.distance_from_face_space(rows) ** 2
        if self.difs_weight > 0.0 and self.model.n_components > 0:
            weights = self.model.project(rows)
            difs2 = np.sum((weights**2) / self.model.eigenvalues, axis=1)
            score2 = score2 + self.difs_weight * self.rho * difs2
        score2 = np.maximum(score2, 0.0)
        if self.room is not None:
            return score2 - self.room.distance_from_face_space(rows) ** 2
        return np.sqrt(score2)

    def calibrate(self, faces: np.ndarray, room: np.ndarray) -> float:
        """Set ``threshold`` halfway between the face scores and the lowest 1 % of room scores.

        Parameters
        ----------
        faces : np.ndarray
            ``(n, h * w)`` standardised face crops.
        room : np.ndarray
            ``(m, h * w)`` standardised room windows.

        Returns
        -------
        float
            The new threshold.
        """
        if self.room is None:
            raise ValueError("calibrate() needs a detector with a room model")
        face_scores = self.score_rows(faces)
        room_scores = self.score_rows(room)
        self.threshold = float(np.median(face_scores) + np.percentile(room_scores, 1)) / 2
        return self.threshold

    def scan(
        self,
        grey: np.ndarray,
        prior: np.ndarray | None = None,
        near: Box | None = None,
    ) -> tuple[Box, float] | tuple[None, float]:
        """Find the most face-like window over all face sizes.

        Parameters
        ----------
        grey : np.ndarray
            ``(H, W)`` frame (grey or BGR; ``uint8`` or float in [0, 1]).
        prior : np.ndarray, optional
            ``(H, W)`` map with values in [0, 1] (e.g. where the picture moves). Windows whose
            central region has a mean prior below ``min_prior_share`` are skipped; if that
            leaves no window below ``threshold``, the frame is searched again without the prior.
        near : tuple of float, optional
            ``(x, y, w, h)`` of the previous face (tracking): only face heights within
            ``0.75 … 1.34`` times its height, and windows whose full-box centre lies within
            half a box of its centre, are searched.

        Returns
        -------
        box : tuple of float or None
            ``(x, y, w, h)`` of the best full-crop window in frame pixels, ``None`` if no
            window was searched.
        eps : float
            Its detector score: ``ε`` (or DFFS+DIFS), or ``score² − ε_room²`` with a room model
            (``inf`` without a box).
        """
        frame = to_grey(grey)
        if prior is not None:
            prior = np.ascontiguousarray(prior, dtype=np.float64)
            if prior.shape != frame.shape:
                raise ValueError(f"prior has shape {prior.shape}, frame {frame.shape}")
            if float(prior.max()) < self.min_prior_share:
                prior = None
        return self._search(frame, prior, near)

    def detect(
        self,
        grey: np.ndarray,
        prior: np.ndarray | None = None,
        near: Box | None = None,
    ) -> tuple[Box, float] | None:
        """Like :meth:`scan`, but ``None`` if there is no box or ``score > threshold``."""
        box, score = self.scan(grey, prior=prior, near=near)
        if box is None or score > self.threshold:
            return None
        return box, score

    def _heights_for(self, frame_height: int) -> tuple[float, ...]:
        """Full-crop face heights in frame pixels to search for a frame of ``frame_height``."""
        if self.face_heights is not None:
            return self.face_heights
        return tuple(frame_height * r for r in self.height_ratios)

    def _score_map(self, small: np.ndarray) -> np.ndarray:
        """Return the score map for one resized frame (smaller = more face-like).

        When ``min_mean_corr`` is enabled, a two-stage pass is used: stage 1 correlates only the
        2 gate kernels (``Ψ̃`` and horizontal ramp ``g_x``) via FFT; stage 2 evaluates exact
        DFFS + DIFS (and optional room space) only on the surviving candidate windows via NumPy
        matrix multiplication, avoiding wasted FFTs on rejected background pixels.
        """
        h, w = self.window
        n = h * w
        small64 = np.asarray(small, dtype=np.float64)
        mean = box_sum(small64, self.window) / n
        var = box_sum(small64**2, self.window) / n - mean**2
        std = np.sqrt(np.maximum(var, 0.0))
        flat = std < self.min_std
        if np.all(flat):
            return np.full(std.shape, np.inf)
        s = np.where(flat, 1.0, std)

        if self.difs_weight <= 0.0 and self.min_mean_corr <= -1.0:
            score2 = face_map_normalized(small64, self.model, self.window, self.min_std)
        elif self.min_mean_corr > -1.0 and self._psi_norm > 0.0:
            # Stage 1: correlate only 2 kernels (mean face + horizontal ramp)
            corr2 = fftconvolve(
                small64.astype(np.float32)[None],
                self._gate_kernels_flip_f32,
                mode="valid",
                axes=(-2, -1),
            ).astype(np.float64)
            i_psi, i_gx = corr2[0], corr2[1]
            # Project out horizontal ramp g_x for side-lighting invariance while rejecting
            # smooth wall gradients whose variance is mostly a linear ramp.
            rem2 = np.maximum(n - (i_gx / s) ** 2, 0.0)
            rem_share = np.sqrt(rem2 / n)
            rem_norm = np.sqrt(np.maximum(rem2, 1e-12))
            mean_corr = ((i_psi - self._psi_gx * i_gx) / s) / (rem_norm * self._psi_norm)
            flat = (
                flat
                | (std * rem_share < self.min_std)
                | (rem_share < 0.45)
                | (mean_corr < self.min_mean_corr)
            )
            valid_ys, valid_xs = np.nonzero(~flat)
            if len(valid_ys) == 0:
                return np.full(std.shape, np.inf)
            # Stage 2: exact DFFS + DIFS (+ optional room space) on surviving candidates only
            if len(valid_ys) <= 2048:
                views = sliding_window_view(small64, (h, w))
                patches = views[valid_ys, valid_xs].reshape(len(valid_ys), n)
                z = (patches - mean[valid_ys, valid_xs, None]) / std[valid_ys, valid_xs, None]
                out = np.full(std.shape, np.inf)
                out[valid_ys, valid_xs] = self.score_rows(z)
                return out
            corr = fftconvolve(
                small64.astype(np.float32)[None],
                self._kernels_flip_f32,
                mode="valid",
                axes=(-2, -1),
            ).astype(np.float64)
            i_u = corr[1:-1]
            weights = i_u / s - self._psi_dot_u[:, None, None]
            score2 = n - 2 * i_psi / s + self._psi2 - np.sum(weights**2, axis=0)
            score2 = np.maximum(score2, 0.0)
            if self.difs_weight > 0.0 and self.model.n_components > 0:
                inv_lam = (self.difs_weight * self.rho) / self.model.eigenvalues
                score2 = score2 + np.sum((weights**2) * inv_lam[:, None, None], axis=0)
            score2[flat] = np.inf
        else:
            corr = correlate_valid(small64, self._kernels)
            i_psi, i_u = corr[0], corr[1:-1]
            weights = i_u / s - self._psi_dot_u[:, None, None]
            score2 = n - 2 * i_psi / s + self._psi2 - np.sum(weights**2, axis=0)
            score2 = np.maximum(score2, 0.0)
            if self.difs_weight > 0.0 and self.model.n_components > 0:
                inv_lam = (self.difs_weight * self.rho) / self.model.eigenvalues
                score2 = score2 + np.sum((weights**2) * inv_lam[:, None, None], axis=0)
            score2[flat] = np.inf

        if self.room is None:
            return np.sqrt(score2)
        room2 = face_map_normalized(small64, self.room, self.window, self.min_std)
        return np.subtract(
            score2, room2, out=np.full_like(score2, np.inf), where=np.isfinite(score2)
        )

    def _to_full_box(self, bx: float, by: float, bw: float, bh: float) -> Box:
        """Expand an inner-region box ``(bx, by, bw, bh)`` to the full ``crop_shape`` layout."""
        y0, y1, x0, x1 = self.crop_region
        sub_h, sub_w = y1 - y0, x1 - x0
        full_h_c, full_w_c = self.crop_shape
        full_w = bw * (full_w_c / sub_w)
        full_h = bh * (full_h_c / sub_h)
        full_x = bx - (x0 / sub_w) * bw
        full_y = by - (y0 / sub_h) * bh
        return (full_x, full_y, full_w, full_h)

    def _search(
        self, frame: np.ndarray, prior: np.ndarray | None, near: Box | None
    ) -> tuple[Box | None, float]:
        """Return the best full box and its score in a single pass across scales.

        When ``near`` is given, each scaled frame is cropped to the search neighbourhood around
        ``near`` before scoring. When ``prior`` is given, both the prior-restricted best and the
        unrestricted best are tracked in the same pass so falling back never recomputes FFTs.
        """
        h, w = self.window
        height, width = frame.shape
        y0, y1, x0, x1 = self.crop_region
        sub_h, sub_w = y1 - y0, x1 - x0
        full_h_c, full_w_c = self.crop_shape
        height_share = sub_h / full_h_c
        # Position of the full-crop centre inside the inner window (in inner-window pixels)
        cx_offset = w * (0.5 * full_w_c - x0) / sub_w
        cy_offset = h * (0.5 * full_h_c - y0) / sub_h

        heights = self._heights_for(height)
        if near is not None:
            heights = tuple(fh for fh in heights if 0.75 * near[3] <= fh <= 1.34 * near[3])
        best_box: Box | None = None
        best_score = np.inf
        prior_box: Box | None = None
        prior_score = np.inf

        for face_height in heights:
            inner_height = face_height * height_share
            scale = h / inner_height
            size = (round(width * scale), round(height * scale))  # (W', H') for cv2
            if size[0] < w or size[1] < h:
                continue
            small = _resize(frame, size)
            sx, sy = size[0] / width, size[1] / height  # exact per-axis factors
            row_off, col_off = 0, 0
            if near is not None:
                nx, ny, nw, nh = near
                max_r, max_c = small.shape[0] - h, small.shape[1] - w
                c_lo = max(0, int(np.floor(nx * sx - cx_offset)) - 1)
                c_hi = min(max_c, int(np.ceil((nx + nw) * sx - cx_offset)) + 1)
                r_lo = max(0, int(np.floor(ny * sy - cy_offset)) - 1)
                r_hi = min(max_r, int(np.ceil((ny + nh) * sy - cy_offset)) + 1)
                if r_lo > r_hi or c_lo > c_hi:
                    continue
                row_off, col_off = r_lo, c_lo
                small_roi = small[r_lo : r_hi + h, c_lo : c_hi + w]
            else:
                small_roi = small

            scores = self._score_map(small_roi)
            if near is not None:
                ys, xs = np.indices(scores.shape)
                nx, ny, nw, nh = near
                off_x = np.abs((xs + col_off + cx_offset) / sx - (nx + nw / 2)) > nw / 2
                off_y = np.abs((ys + row_off + cy_offset) / sy - (ny + nh / 2)) > nh / 2
                scores[off_x | off_y] = np.inf

            if prior is not None:
                p_small = _resize(prior, size)
                if near is not None:
                    p_small = p_small[
                        row_off : row_off + small_roi.shape[0],
                        col_off : col_off + small_roi.shape[1],
                    ]
                p_scores = np.where(
                    self._central_prior(p_small) >= self.min_prior_share, scores, np.inf
                )
                pr, pc = best_location(p_scores)
                if p_scores[pr, pc] < prior_score:
                    prior_score = float(p_scores[pr, pc])
                    prior_box = self._to_full_box(
                        (pc + col_off) / sx, (pr + row_off) / sy, w / sx, h / sy
                    )

            row, col = best_location(scores)
            if scores[row, col] < best_score:
                best_score = float(scores[row, col])
                best_box = self._to_full_box(
                    (col + col_off) / sx, (row + row_off) / sy, w / sx, h / sy
                )

        if prior is not None and prior_box is not None and prior_score <= self.threshold:
            return prior_box, prior_score
        return best_box, best_score

    def _central_prior(self, prior: np.ndarray) -> np.ndarray:
        """Mean prior over the central region of every window, as a face-map-sized array."""
        h, w = self.window
        r0, r1 = h // 4, max(h // 4 + 1, (3 * h) // 4)
        c0, c1 = w // 5, max(w // 5 + 1, (4 * w) // 5)
        share = box_sum(prior, (r1 - r0, c1 - c0)) / ((r1 - r0) * (c1 - c0))
        n_rows, n_cols = prior.shape[0] - h + 1, prior.shape[1] - w + 1
        return share[r0:r0 + n_rows, c0:c0 + n_cols]


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize to ``size = (width, height)``; area averaging when shrinking."""
    if size == (image.shape[1], image.shape[0]):
        return image
    shrinking = size[0] < image.shape[1]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


def _as_scene(scene: np.ndarray, window: tuple[int, int], model: EigenfaceModel) -> np.ndarray:
    """Check the scene, the window and the model, and return the scene as float64."""
    scene = np.asarray(scene, dtype=np.float64)
    h, w = window
    if scene.ndim != 2:
        raise ValueError(f"expected a 2-D grey scene, got shape {scene.shape}")
    if scene.shape[0] < h or scene.shape[1] < w:
        raise ValueError(f"window {h} x {w} does not fit into scene {scene.shape}")
    if model.mean.shape != (h * w,):
        raise ValueError(f"model has {model.mean.size} pixels, window {h} x {w} has {h * w}")
    return scene


def _check_standardised(model: EigenfaceModel) -> None:
    """Raise if ``Ψ̃`` or an eigenface does not sum to zero (model not trained standardised)."""
    n = model.mean.size
    sums = np.concatenate([[model.mean.sum()], model.components.sum(axis=0)])
    if np.any(np.abs(sums) > _ZERO_SUM_TOL * n):
        raise ValueError("the normalised face map needs a model trained on standardised faces")


def _correlations(
    scene: np.ndarray, model: EigenfaceModel, window: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``I ⊗ Ψ`` and the stack ``I ⊗ u_i`` (one FFT pass for all kernels)."""
    h, w = window
    kernels = np.concatenate([model.mean[None], model.components.T]).reshape(-1, h, w)
    corr = correlate_valid(scene, kernels)
    return corr[0], corr[1:]


def _positions(
    scene: np.ndarray, window: tuple[int, int], positions: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Rows, columns and output shape for all windows or for the given positions."""
    if positions is None:
        shape = (scene.shape[0] - window[0] + 1, scene.shape[1] - window[1] + 1)
        rows, cols = np.indices(shape).reshape(2, -1)
        return rows, cols, shape
    positions = np.asarray(positions, dtype=np.intp).reshape(-1, 2)
    return positions[:, 0], positions[:, 1], (len(positions),)


def _windows_at(
    scene: np.ndarray, window: tuple[int, int], rows: np.ndarray, cols: np.ndarray
) -> Iterator[tuple[slice, np.ndarray]]:
    """Yield ``(slice, windows as rows)`` in batches of at most ``_CHUNK`` windows."""
    views = sliding_window_view(scene, window)  # (H − h + 1, W − w + 1, h, w), no copy
    for start in range(0, len(rows), _CHUNK):
        chunk = slice(start, start + _CHUNK)
        batch = views[rows[chunk], cols[chunk]]
        yield chunk, batch.reshape(len(batch), -1)
