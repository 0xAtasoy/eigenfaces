"""Recognition in face space (Turk & Pentland, 1991): nearest class, distance from face space.

Written with NumPy only. A face image is projected into face space (Eq. 7); its weight vector
``Ω`` is compared with the stored references of the enrolled people (Eq. 8), and its distance
from face space ``ε`` (Eq. 9) tells whether it looks like a face at all. With the two
thresholds ``θ_class`` and ``θ_face`` the paper distinguishes four cases:

1. near face space and near a face class: the person is recognised;
2. near face space but not near any class: an unknown face;
3. far from face space but near a class: not a face (the weights alone would mislead);
4. far from face space and not near a class: not a face.

The paper also proposes "eliminating the background": multiplying the input image by a 2-D
Gaussian window centred on the face (:func:`gaussian_window`), so that the background counts
less. This only makes sense for aligned crops, where the face really is in the centre of the
image; in raw images such as the AT&T photos the window also cuts into faces that are off centre.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np

from eigenfaces import config
from eigenfaces.align import standardize as standardize_rows
from eigenfaces.eigenfaces import EigenfaceModel, fit_eigenfaces

UNKNOWN = "Unknown"
NOT_A_FACE = "Not a face"
METRICS = ("euclidean", "cosine")
RULES = ("1nn", "centroid")


def pairwise_distances(A: np.ndarray, B: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Distances between every row of ``A`` and every row of ``B``.

    Parameters
    ----------
    A : np.ndarray
        ``(n, k)`` vectors as rows (one 1-D vector is treated as one row).
    B : np.ndarray
        ``(m, k)`` vectors as rows.
    metric : {"euclidean", "cosine"}
        ``"euclidean"``: ``‖a − b‖``, computed as ``sqrt(‖a‖² + ‖b‖² − 2 a·b)`` (clipped at 0
        against rounding errors). ``"cosine"``: ``1 − a·b / (‖a‖ ‖b‖)``, which ignores the
        length of the vectors (a zero vector has distance 1 to everything).

    Returns
    -------
    np.ndarray
        ``(n, m)`` distances.
    """
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    B = np.atleast_2d(np.asarray(B, dtype=np.float64))
    if metric == "euclidean":
        squared = (A**2).sum(axis=1)[:, None] + (B**2).sum(axis=1)[None, :] - 2.0 * A @ B.T
        return np.sqrt(np.maximum(squared, 0.0))
    if metric == "cosine":
        norms = np.linalg.norm(A, axis=1)[:, None] * np.linalg.norm(B, axis=1)[None, :]
        similarity = np.divide(A @ B.T, norms, out=np.zeros((len(A), len(B))), where=norms > 0)
        return np.clip(1.0 - similarity, 0.0, 2.0)
    raise ValueError(f"unknown metric {metric!r}; use one of {METRICS}")


def threshold_at_far(stranger_distances: np.ndarray, far: float) -> float:
    """Threshold that accepts at most a share ``far`` of the strangers (false accept rate).

    A query is accepted if its distance is strictly below the threshold. With the distances
    sorted, ``d[k]`` for ``k = floor(far * n)`` lets at most ``k`` strangers pass.

    Parameters
    ----------
    stranger_distances : np.ndarray
        Distances of strangers (people who are not enrolled) to their nearest reference.
    far : float
        Target false accept rate in [0, 1].

    Returns
    -------
    float
        The threshold (``inf`` if every stranger may pass).
    """
    d = np.sort(np.asarray(stranger_distances, dtype=np.float64).ravel())
    k = int(np.floor(far * len(d) + 1e-9))  # + 1e-9: 0.05 * 100 must give 5, not 4
    return float(d[k]) if k < len(d) else float("inf")


def gaussian_window(
    shape: tuple[int, int] = config.CROP_SHAPE, sigma: tuple[float, float] = (40.0, 30.0)
) -> np.ndarray:
    """2-D Gaussian window centred on the image: the paper's "eliminating the background".

    ``w(r, c) = exp(-1/2 (r² / σy² + c² / σx²))`` with ``r`` and ``c`` measured from the centre
    ``((h - 1) / 2, (w - 1) / 2)``. Multiplying an aligned crop by it keeps the face and fades
    out the background towards the edges.

    Parameters
    ----------
    shape : tuple of int
        ``(height, width)`` of the window.
    sigma : tuple of float
        ``(σy, σx)`` in pixels of a 112 x 92 crop; scaled to ``shape`` as ``σy · h / 112`` and
        ``σx · w / 92``.

    Returns
    -------
    np.ndarray
        ``(height, width)`` float64 window with values in (0, 1], largest at the centre.
    """
    height, width = shape
    sigma_y = sigma[0] * height / config.CROP_SHAPE[0]
    sigma_x = sigma[1] * width / config.CROP_SHAPE[1]
    r = np.arange(height) - (height - 1) / 2
    c = np.arange(width) - (width - 1) / 2
    return np.exp(-0.5 * (r[:, None] ** 2 / sigma_y**2 + c[None, :] ** 2 / sigma_x**2))


@dataclass(frozen=True)
class Prediction:
    """Result for one image.

    Attributes
    ----------
    label : str
        The recognised name, :data:`UNKNOWN` or :data:`NOT_A_FACE`.
    nearest : str
        The nearest enrolled person, whatever the decision.
    distance : float
        Distance ``ε_k`` to that person's nearest reference (Eq. 8).
    dffs : float
        Distance from face space ``ε`` (Eq. 9).
    case : int
        The paper's case 1-4 (see the module docstring).
    """

    label: str
    nearest: str
    distance: float
    dffs: float
    case: int


class EigenfaceRecognizer:
    """Eigenface recognition with rejection of unknown faces and non-faces.

    Parameters
    ----------
    n_components : int
        Number of eigenfaces ``M'`` (fewer if the training images do not give that many).
    metric : {"euclidean", "cosine"}
        Distance between weight vectors (the paper uses the Euclidean distance).
    rule : {"1nn", "centroid"}
        Compare with every enrolment image (``"1nn"``) or with the mean weight vector of each
        person (``"centroid"``, the paper's class vectors ``Ω_k``, Eq. 8).
    standardize : bool
        Give every image zero mean and unit standard deviation before anything else; this
        removes the overall brightness and contrast (not in the paper).
    theta_class : float
        Threshold on the distance to the nearest class (the paper's ``θ_ε``).
    theta_face : float
        Threshold on the distance from face space.
    window : np.ndarray, optional
        Weights the size of one image (for example :func:`gaussian_window`), stored flattened
        as ``window``. In :meth:`prepare`, when ``standardize`` is True, each image is first
        centred and scaled with its window-weighted mean and standard deviation before being
        multiplied by ``window`` — removing global brightness first so that a uniform bright
        wall is not turned into a Gaussian oval. When ``standardize`` is False, each image is
        simply multiplied by ``window``. Only for aligned crops.
    min_std : float
        When ``standardize`` is True, images with a smaller (window-weighted) standard
        deviation count as flat in :meth:`predict` and receive ``dffs = inf`` (not a face).
    """

    def __init__(
        self,
        n_components: int = 30,
        metric: str = "cosine",
        rule: str = "1nn",
        standardize: bool = True,
        theta_class: float = np.inf,
        theta_face: float = np.inf,
        window: np.ndarray | None = None,
        min_std: float = 1e-8,
    ) -> None:
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}; use one of {RULES}")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}; use one of {METRICS}")
        self.n_components = n_components
        self.metric = metric
        self.rule = rule
        self.standardize = standardize
        self.theta_class = theta_class
        self.theta_face = theta_face
        self.min_std = float(min_std)
        self.window = None if window is None else np.asarray(window, dtype=np.float64).ravel()
        self.model: EigenfaceModel | None = None
        self.references: np.ndarray | None = None
        self.reference_labels: np.ndarray | None = None

    # -- preparation and face space ---------------------------------------------------------

    def _as_rows(self, X: np.ndarray) -> np.ndarray:
        """Convert images to ``(n, D)`` float64 rows and validate the window size."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 3:
            X = X.reshape(len(X), -1)
        X = np.atleast_2d(X)
        if self.window is not None and X.shape[1] != self.window.size:
            raise ValueError(
                f"images have {X.shape[1]} pixels, the window {self.window.size}"
            )
        return X

    def row_std(self, X: np.ndarray) -> np.ndarray:
        """Return the standard deviation of each image (window-weighted if ``window`` is set)."""
        rows = self._as_rows(X)
        if self.window is None:
            return rows.std(axis=1)
        weights = self.window / self.window.sum()
        mean = rows @ weights
        return np.sqrt(((rows - mean[:, None]) ** 2) @ weights)

    def prepare(self, X: np.ndarray) -> np.ndarray:
        """Images as rows ``(n, D)``: weighted-standardised and windowed (if configured).

        When both ``window`` and ``standardize`` are enabled, the mean and standard deviation
        are computed with the window weights and subtracted *before* multiplying by ``window``:
        ``w · (x − μ_w) / σ_w``. Subtracting the mean first keeps the background from biasing
        the statistics while preventing a flat bright wall from being shaped into a Gaussian
        blob that looks close to face space.

        Parameters
        ----------
        X : np.ndarray
            One image as a row ``(D,)``, rows ``(n, D)`` or images ``(n, H, W)``.

        Returns
        -------
        np.ndarray
            ``(n, D)`` float64 rows.

        Raises
        ------
        ValueError
            If the images do not have the size of ``window``.
        """
        rows = self._as_rows(X)
        if self.window is None:
            return standardize_rows(rows) if self.standardize else rows
        if not self.standardize:
            return rows * self.window
        weights = self.window / self.window.sum()
        mean = rows @ weights
        centred = rows - mean[:, None]
        std = np.sqrt((centred**2) @ weights)
        normalised = np.divide(
            centred, std[:, None], out=np.zeros_like(centred), where=std[:, None] > 1e-8
        )
        return normalised * self.window

    def _fitted(self) -> EigenfaceModel:
        """Return the face space, or fail if :meth:`fit` has not been called."""
        if self.model is None:
            raise RuntimeError("call fit() first")
        return self.model

    def weights(self, X: np.ndarray) -> np.ndarray:
        """Weights ``Ω`` of images in face space (Eq. 7), ``(n, M')``."""
        return self._fitted().project(self.prepare(X))

    def fit(
        self, X: np.ndarray, y: Sequence | np.ndarray, background: np.ndarray | None = None
    ) -> Self:
        """Build face space and store the references of the enrolled people.

        Parameters
        ----------
        X : np.ndarray
            Enrolment images (rows or ``(n, H, W)``).
        y : array-like
            Name (or label) of each enrolment image.
        background : np.ndarray, optional
            Extra face images used ONLY to build face space (for example AT&T faces), so that
            the eigenfaces describe faces in general; they are not enrolled.

        Returns
        -------
        EigenfaceRecognizer
            ``self``, so that ``EigenfaceRecognizer(...).fit(X, y)`` works.
        """
        P = self.prepare(X)
        y = np.asarray(y)
        if len(y) != len(P):
            raise ValueError(f"got {len(y)} labels for {len(P)} images")
        training = P if background is None else np.vstack([P, self.prepare(background)])
        face_space = fit_eigenfaces(training)
        self.model = face_space.truncate(min(self.n_components, face_space.n_components))
        W = self.model.project(P)
        if self.rule == "1nn":
            self.references, self.reference_labels = W, y
        else:  # class vectors Ω_k: the mean weights of each person (Eq. 8)
            classes = np.unique(y)
            self.references = np.stack([W[y == c].mean(axis=0) for c in classes])
            self.reference_labels = classes
        return self

    # -- recognition ------------------------------------------------------------------------

    def _distances(self, P: np.ndarray) -> np.ndarray:
        """Distances of prepared rows to every reference, ``(n, n_references)``."""
        model = self._fitted()
        return pairwise_distances(model.project(P), self.references, self.metric)

    def _nearest(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Label of and distance to the nearest reference for prepared rows."""
        D = self._distances(P)
        nearest = D.argmin(axis=1)
        return self.reference_labels[nearest], D[np.arange(len(D)), nearest]

    def match(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest enrolled person of each image, without any threshold.

        Parameters
        ----------
        X : np.ndarray
            Images (rows or ``(n, H, W)``).

        Returns
        -------
        labels : np.ndarray
            ``(n,)`` label of the nearest reference.
        distances : np.ndarray
            ``(n,)`` distance ``ε_k`` to it.
        """
        return self._nearest(self.prepare(X))

    def predict(self, X: np.ndarray) -> list[Prediction]:
        """Recognise images with the paper's four cases.

        "Near" means strictly below the threshold: ``ε_k < θ_class`` for the nearest class
        and ``ε < θ_face`` for face space.

        Parameters
        ----------
        X : np.ndarray
            Images (rows or ``(n, H, W)``).

        Returns
        -------
        list of Prediction
            One prediction per image.
        """
        P = self.prepare(X)
        labels, distances = self._nearest(P)
        dffs = self._fitted().distance_from_face_space(P)  # ε (Eq. 9)
        if self.standardize:
            dffs = np.where(self.row_std(X) < self.min_std, np.inf, dffs)
        predictions = []
        for label, distance, eps in zip(labels, distances, dffs, strict=True):
            near_class, near_face = distance < self.theta_class, eps < self.theta_face
            if near_face and near_class:
                name, case = str(label), 1
            elif near_face:
                name, case = UNKNOWN, 2
            else:
                name, case = NOT_A_FACE, 3 if near_class else 4
            predictions.append(Prediction(name, str(label), float(distance), float(eps), case))
        return predictions

    # -- thresholds -------------------------------------------------------------------------

    def impostor_distances(self, X: np.ndarray, y: Sequence | np.ndarray) -> np.ndarray:
        """Distance of every image to the nearest reference of ANOTHER person.

        This is how close an enrolled person comes to being mistaken for someone else; it
        stands in for strangers when no real strangers are available.

        Parameters
        ----------
        X : np.ndarray
            Images (rows or ``(n, H, W)``).
        y : array-like
            The true label of each image.

        Returns
        -------
        np.ndarray
            ``(n,)`` distances (``inf`` if no other person is enrolled).
        """
        D = self._distances(self.prepare(X))
        same_person = self.reference_labels[None, :] == np.asarray(y)[:, None]
        return np.where(same_person, np.inf, D).min(axis=1)

    def genuine_distances(
        self, X: np.ndarray, y: Sequence | np.ndarray, gap: int = 3
    ) -> np.ndarray:
        """Distance of every image to the nearest OTHER image of the same person.

        Images within ``gap`` positions of each other (in the order of ``X``) are skipped:
        consecutive camera frames are almost identical and would make the distances look far
        too small. Only people with more than ``2 * gap + 1`` images are used.

        Parameters
        ----------
        X : np.ndarray
            Images (rows or ``(n, H, W)``), each person's images in capture order.
        y : array-like
            Label of each image.
        gap : int
            Neighbouring positions to skip.

        Returns
        -------
        np.ndarray
            Distances of all used images, person after person.
        """
        W = self.weights(X)
        y = np.asarray(y)
        result = []
        for person in dict.fromkeys(y.tolist()):  # in order of first appearance
            index = np.flatnonzero(y == person)
            if len(index) <= 2 * gap + 1:
                continue
            D = pairwise_distances(W[index], W[index], self.metric)
            positions = np.arange(len(index))
            D[np.abs(positions[:, None] - positions[None, :]) <= gap] = np.inf
            result.append(D.min(axis=1))
        return np.concatenate(result) if result else np.empty(0)

    def calibrate(
        self,
        stranger_groups: Sequence[np.ndarray],
        far: float = 0.01,
        genuine: np.ndarray | None = None,
    ) -> float:
        """Choose ``θ_class`` from stranger distances and store it.

        For every non-empty group of stranger distances the threshold that accepts at most a
        share ``far`` of them is computed (:func:`threshold_at_far`); the smallest, i.e. the
        strictest, is used. Strangers from another dataset (for example AT&T faces against
        webcam photos) are much farther away than a stranger in front of the same camera
        would be; so if genuine distances are given and ``θ`` lies above their 95th percentile
        ``g95``, ``θ`` is moved to the geometric mean ``sqrt(θ · g95)``.

        Parameters
        ----------
        stranger_groups : sequence of np.ndarray
            Distances of strangers to their nearest reference, one array per source.
        far : float
            Target false accept rate.
        genuine : np.ndarray, optional
            Distances of enrolled people to their own other images
            (see :meth:`genuine_distances`).

        Returns
        -------
        float
            The new ``θ_class``.
        """
        thresholds = [threshold_at_far(group, far) for group in stranger_groups if len(group)]
        if not thresholds:
            raise ValueError("need at least one non-empty group of stranger distances")
        theta = min(thresholds)
        if genuine is not None and len(genuine):
            g95 = float(np.percentile(genuine, 95))
            if theta > g95:
                theta = float(np.sqrt(theta * g95))
        self.theta_class = float(theta)
        return self.theta_class
