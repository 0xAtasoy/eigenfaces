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

from eigenfaces.align import standardize, to_grey
from eigenfaces.eigenfaces import EigenfaceModel

Box = tuple[float, float, float, float]  # (x, y, w, h) in pixels

FACE_HEIGHTS = (150, 180, 215, 255, 300, 355, 420, 480)  # face sizes searched, frame pixels
ROOM_MAX_IOU = 0.2  # a window that overlaps the face more than this is not "room"
ROOM_MIN_STD = 0.03  # flatter windows are skipped by the detector anyway

_CHUNK = 512  # windows per batch in the brute-force references (limits memory)
_ZERO_SUM_TOL = 1e-6  # |sum| of Ψ̃ or u_i (per pixel) above which a model is not standardised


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
    """Intersection over union of two ``(x, y, w, h)`` boxes, in [0, 1]."""
    w = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def room_windows(
    grey: np.ndarray,
    face: Box,
    window: tuple[int, int],
    rng: np.random.Generator,
    per_height: int = 6,
    face_heights: Sequence[float] = FACE_HEIGHTS,
) -> np.ndarray:
    """Random windows of a frame that do NOT show the face: examples of the room.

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
    face_heights : sequence of float
        Face heights in frame pixels.

    Returns
    -------
    np.ndarray
        ``(n, h * w)`` standardised windows as rows.
    """
    frame = to_grey(grey)
    h, w = window
    height, width = frame.shape
    rows = []
    for face_height in face_heights:
        scale = h / face_height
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
    face-space window; the smallest distance from face space over all positions and sizes wins.

    Our extension (not in the paper): with a ``room`` model, a second eigenspace built from
    windows of the room (:func:`room_windows`), the smallest ``ε² − ε_room²`` wins instead. A
    window must then be near face space AND far from the space of the room. The distance from face
    space alone often prefers a smooth piece of wall or furniture to the real face.

    Parameters
    ----------
    model : EigenfaceModel
        Face space trained on standardised faces of the window size.
    window : tuple of int
        ``(h, w)`` size of the face-space images, e.g. ``(28, 23)``.
    face_heights : sequence of float
        Face heights in frame pixels to search.
    threshold : float
        :meth:`detect` returns ``None`` if the best ``ε`` is larger.
    min_std : float
        Windows with a smaller standard deviation (flat, e.g. a white wall) are skipped.
    min_prior_share : float
        With a prior map, windows whose central region has a smaller mean prior are skipped.
    room : EigenfaceModel, optional
        Eigenspace of standardised room windows of the same size.
    """

    def __init__(
        self,
        model: EigenfaceModel,
        window: tuple[int, int],
        face_heights: Sequence[float] = FACE_HEIGHTS,
        threshold: float = np.inf,
        min_std: float = 0.03,
        min_prior_share: float = 0.25,
        room: EigenfaceModel | None = None,
    ) -> None:
        h, w = (int(v) for v in window)
        if model.mean.shape != (h * w,):
            raise ValueError(f"model has {model.mean.size} pixels, window {h} x {w} has {h * w}")
        _check_standardised(model)
        if room is not None:
            if room.mean.shape != model.mean.shape:
                raise ValueError("the room model and the face model need the same window")
            _check_standardised(room)
        self.model = model
        self.room = room
        self.window = (h, w)
        self.face_heights = tuple(float(fh) for fh in face_heights)
        self.threshold = float(threshold)
        self.min_std = float(min_std)
        self.min_prior_share = float(min_prior_share)

    def calibrate(self, faces: np.ndarray, room: np.ndarray) -> float:
        """Set the threshold between the scores of known faces and of room windows.

        It lies halfway between the median score of the faces and the 1st percentile of the room
        windows (the room windows that look most like a face).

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

        def scores(rows: np.ndarray) -> np.ndarray:
            return (self.model.distance_from_face_space(rows) ** 2
                    - self.room.distance_from_face_space(rows) ** 2)

        self.threshold = float(np.median(scores(faces)) + np.percentile(scores(room), 1)) / 2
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
            central region (rows ``h/4 … 3h/4``, columns ``w/5 … 4w/5``) has a mean prior below
            ``min_prior_share`` are skipped; if that leaves no window below the threshold, the
            frame is searched again without the prior.
        near : tuple of float, optional
            ``(x, y, w, h)`` of the previous face (tracking): only face heights within
            ``0.75 … 1.34`` times its height, and windows whose centre lies within half a box of
            its centre, are searched.

        Returns
        -------
        box : tuple of float or None
            ``(x, y, w, h)`` of the best window in frame pixels, ``None`` if no window was
            searched.
        eps : float
            Its distance from face space ``ε``, or ``ε² − ε_room²`` with a room model
            (``inf`` without a box).
        """
        frame = to_grey(grey)
        if prior is not None:
            prior = np.ascontiguousarray(prior, dtype=np.float64)
            if prior.shape != frame.shape:
                raise ValueError(f"prior has shape {prior.shape}, frame {frame.shape}")
            box, score = self._search(frame, prior, near)
            if box is not None and score <= self.threshold:
                return box, score
        return self._search(frame, None, near)

    def _score_map(self, small: np.ndarray) -> np.ndarray:
        """Score of every window (small = face): ``ε``, or ``ε² − ε_room²`` with a room model."""
        eps2 = face_map_normalized(small, self.model, self.window, self.min_std)
        if self.room is None:
            return np.sqrt(eps2)
        room2 = face_map_normalized(small, self.room, self.window, self.min_std)
        return np.subtract(eps2, room2, out=np.full_like(eps2, np.inf), where=np.isfinite(eps2))

    def detect(
        self,
        grey: np.ndarray,
        prior: np.ndarray | None = None,
        near: Box | None = None,
    ) -> tuple[Box, float] | None:
        """Like :meth:`scan`, but ``None`` if there is no box or ``ε > threshold``.

        Parameters
        ----------
        grey : np.ndarray
            ``(H, W)`` frame.
        prior : np.ndarray, optional
            Prior map, see :meth:`scan`.
        near : tuple of float, optional
            Previous box for tracking, see :meth:`scan`.

        Returns
        -------
        tuple or None
            ``((x, y, w, h), ε)`` of the face, or ``None``.
        """
        box, eps = self.scan(grey, prior, near)
        if box is None or eps > self.threshold:
            return None
        return box, eps

    def _search(
        self, frame: np.ndarray, prior: np.ndarray | None, near: Box | None
    ) -> tuple[Box | None, float]:
        """Return the best box and its score (``(None, inf)`` if every window was skipped)."""
        h, w = self.window
        height, width = frame.shape
        heights = self.face_heights
        if near is not None:
            heights = tuple(fh for fh in heights if 0.75 * near[3] <= fh <= 1.34 * near[3])
        best_box: Box | None = None
        best_score = np.inf
        for face_height in heights:
            scale = h / face_height
            size = (round(width * scale), round(height * scale))  # (W', H') for cv2
            if size[0] < w or size[1] < h:
                continue
            small = _resize(frame, size)
            sx, sy = size[0] / width, size[1] / height  # exact per-axis factors
            scores = self._score_map(small)
            if prior is not None:
                scores[self._central_prior(_resize(prior, size)) < self.min_prior_share] = np.inf
            if near is not None:
                ys, xs = np.indices(scores.shape)
                nx, ny, nw, nh = near
                off_x = np.abs((xs + w / 2) / sx - (nx + nw / 2)) > nw / 2
                off_y = np.abs((ys + h / 2) / sy - (ny + nh / 2)) > nh / 2
                scores[off_x | off_y] = np.inf
            row, col = best_location(scores)
            if scores[row, col] < best_score:
                best_score = float(scores[row, col])
                best_box = (col / sx, row / sy, w / sx, h / sy)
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
