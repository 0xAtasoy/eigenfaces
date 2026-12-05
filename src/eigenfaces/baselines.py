"""Comparison methods: Fisherfaces, LBPH and (optionally) ArcFace. COMPARISON ONLY.

Nothing in this module is part of our method. It exists only to compare Eigenfaces with other
face-recognition methods in the notebook, and it is the one place of the package where
scikit-learn, scikit-image and onnxruntime may be used (see CLAUDE.md). Eigenfaces itself —
face space, projection, minimum distance, distance from face space, thresholds — is written
with NumPy in :mod:`eigenfaces.eigenfaces`, :mod:`eigenfaces.recognition` and
:mod:`eigenfaces.evaluation`.

- **Fisherfaces** (Belhumeur, Hespanha & Kriegman, 1997): PCA to ``N − c`` dimensions, then
  linear discriminant analysis, which looks for the directions that separate the people best.
- **LBPH** (Ahonen, Hadid & Pietikäinen, 2006): histograms of local binary patterns in a grid of
  cells, compared with the chi-square distance.
- **ArcFace** (Deng et al., 2019): a deep network (InsightFace ``buffalo_sc``, MobileFaceNet
  ``w600k_mbf``) that maps an aligned face to a 512-d unit vector. Optional: it needs
  ``onnxruntime`` (``uv sync --extra arcface``) and downloads its model on first use.
"""

import io
import urllib.request
import warnings
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics.pairwise import additive_chi2_kernel

from eigenfaces import config
from eigenfaces.align import similarity_transform, to_grey
from eigenfaces.eigenfaces import EigenfaceModel, fit_eigenfaces
from eigenfaces.recognition import RULES, pairwise_distances
from eigenfaces.yunet import YuNet

MATCHER_METRICS = ("euclidean", "cosine", "chi2")
LBP_BINS = 59  # "nri_uniform" with 8 neighbours: 58 uniform patterns + 1 for all others

ARCFACE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
ARCFACE_DIR = config.MODELS_DIR / "buffalo_sc"
ARCFACE_PATH = ARCFACE_DIR / "w600k_mbf.onnx"
ARCFACE_SIZE = 112
# (x, y) of the 5 landmarks in a 112 x 112 ArcFace input, in YuNet's order (image left first)
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)
ARCFACE_TEMPLATE.setflags(write=False)
ARCFACE_PADDING = 16  # px of edge padding around a crop before detection, as for AT&T
ARCFACE_UPSCALE = 2.0  # crops are small for YuNet: detect on a 2x larger image


def _rows(X: np.ndarray) -> np.ndarray:
    """Return images or vectors as float64 rows ``(n, D)`` (one 1-D vector becomes one row)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None]
    return X.reshape(len(X), -1)


def chi2_distance(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Chi-square distance between histograms, ``Σ (a − b)² / (a + b)``.

    Computed as the negative of scikit-learn's ``additive_chi2_kernel`` (terms with
    ``a + b = 0`` count as 0).

    Parameters
    ----------
    A : np.ndarray
        ``(n, k)`` non-negative histograms as rows.
    B : np.ndarray
        ``(m, k)`` non-negative histograms as rows.

    Returns
    -------
    np.ndarray
        ``(n, m)`` distances.
    """
    return -additive_chi2_kernel(_rows(A), _rows(B))


def lbp_histograms(images: np.ndarray, grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    """LBPH features: local-binary-pattern histograms in a grid of cells.

    Every pixel is coded by comparing it with its 8 neighbours on a circle of radius 1
    (``"nri_uniform"``: 58 uniform patterns and one code for all other patterns, 59 bins). The
    image is cut into ``grid`` cells; the histogram of each cell is normalised to sum 1, and the
    histograms are concatenated.

    Parameters
    ----------
    images : np.ndarray
        ``(n, H, W)`` grey images, one ``(H, W)`` image, or rows of length ``112 * 92``.
    grid : tuple of int
        ``(rows, columns)`` of cells.

    Returns
    -------
    np.ndarray
        ``(n, rows * columns * 59)`` features.
    """
    images = np.asarray(images, dtype=np.float64)
    pixels = config.CROP_SHAPE[0] * config.CROP_SHAPE[1]
    if images.ndim == 2 and images.shape[1] == pixels:
        images = images.reshape(-1, *config.CROP_SHAPE)
    elif images.ndim == 1 and images.size == pixels:
        images = images.reshape(1, *config.CROP_SHAPE)
    elif images.ndim == 2:
        images = images[None]
    if images.ndim != 3:
        raise ValueError(f"cannot compute LBP histograms of shape {images.shape}")

    # cell borders at round(k * size / cells): 92 columns in 8 cells give widths 11 and 12
    row_edges = np.linspace(0, images.shape[1], grid[0] + 1).astype(int)
    col_edges = np.linspace(0, images.shape[2], grid[1] + 1).astype(int)
    features = np.empty((len(images), grid[0] * grid[1] * LBP_BINS))
    for i, image in enumerate(images):
        with warnings.catch_warnings():  # skimage warns about float images; ours are k / 255
            warnings.filterwarnings("ignore", message=".*floating-point images.*")
            codes = local_binary_pattern(image, P=8, R=1, method="nri_uniform").astype(int)
        histograms = [
            np.bincount(codes[r0:r1, c0:c1].ravel(), minlength=LBP_BINS)
            for r0, r1 in zip(row_edges[:-1], row_edges[1:], strict=True)
            for c0, c1 in zip(col_edges[:-1], col_edges[1:], strict=True)
        ]
        H = np.asarray(histograms, dtype=np.float64)
        features[i] = (H / H.sum(axis=1, keepdims=True)).ravel()
    return features


class Fisherfaces:
    """Fisherfaces: PCA to ``N − c`` dimensions, then linear discriminant analysis.

    With ``N`` training images of ``c`` people, the within-class scatter matrix has rank at
    most ``N − c``; PCA (our :func:`~eigenfaces.eigenfaces.fit_eigenfaces`) first reduces the
    images to that many dimensions, then scikit-learn's LDA finds at most ``c − 1`` directions
    that separate the people. Shrinkage (Ledoit-Wolf for ``"auto"``) keeps the within-class
    covariance well conditioned when there are few images per person.

    Parameters
    ----------
    shrinkage : "auto", float or None
        Passed to :class:`~sklearn.discriminant_analysis.LinearDiscriminantAnalysis`
        (``solver="eigen"``).
    """

    def __init__(self, shrinkage: str | float | None = "auto") -> None:
        self.shrinkage = shrinkage
        self.pca: EigenfaceModel | None = None
        self.lda: LinearDiscriminantAnalysis | None = None

    def fit(self, X: np.ndarray, y: Sequence | np.ndarray) -> Self:
        """Fit PCA and LDA on training images (rows or ``(n, H, W)``) with labels ``y``."""
        X, y = _rows(X), np.asarray(y)
        n_dimensions = len(X) - len(np.unique(y))  # N − c
        if n_dimensions < 1:
            raise ValueError("Fisherfaces need more training images than people")
        full = fit_eigenfaces(X)
        self.pca = full.truncate(min(n_dimensions, full.n_components))
        self.lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage=self.shrinkage)
        self.lda.fit(self.pca.project(X), y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project images into the ``c − 1`` dimensional Fisher space."""
        if self.pca is None or self.lda is None:
            raise RuntimeError("call fit() first")
        return self.lda.transform(self.pca.project(_rows(X)))


class FeatureMatcher:
    """Nearest-reference matching on any features, with the interface of the recogniser.

    Parameters
    ----------
    transform : object, callable or None
        How to turn images into features: an object with ``fit(X, y)`` and ``transform(X)``
        (fitted on the enrolment images, for example :class:`Fisherfaces`), a function of the
        images (for example :func:`lbp_histograms`), or None to use the pixels / given features
        as they are.
    rule : {"1nn", "centroid"}
        Compare with every enrolment image or with the mean features of each person.
    metric : {"euclidean", "cosine", "chi2"}
        Distance between features.
    """

    def __init__(
        self,
        transform: object | Callable[[np.ndarray], np.ndarray] | None = None,
        rule: str = "1nn",
        metric: str = "euclidean",
    ) -> None:
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}; use one of {RULES}")
        if metric not in MATCHER_METRICS:
            raise ValueError(f"unknown metric {metric!r}; use one of {MATCHER_METRICS}")
        self.transform = transform
        self.rule = rule
        self.metric = metric
        self.references: np.ndarray | None = None
        self.reference_labels: np.ndarray | None = None

    def _learns(self) -> bool:
        """Whether the transform is fitted on the enrolment images."""
        return hasattr(self.transform, "fit") and hasattr(self.transform, "transform")

    def features(self, X: np.ndarray) -> np.ndarray:
        """Features of images, ``(n, k)``."""
        if self.transform is None:
            return _rows(X)
        if self._learns():
            return _rows(self.transform.transform(X))
        return _rows(self.transform(X))

    def fit(self, X: np.ndarray, y: Sequence | np.ndarray) -> Self:
        """Fit the transform (if it learns) and store the references of the enrolled people."""
        y = np.asarray(y)
        if self._learns():
            self.transform.fit(X, y)
        F = self.features(X)
        if len(y) != len(F):
            raise ValueError(f"got {len(y)} labels for {len(F)} images")
        if self.rule == "1nn":
            self.references, self.reference_labels = F, y
        else:
            people = np.unique(y)
            self.references = np.stack([F[y == p].mean(axis=0) for p in people])
            self.reference_labels = people
        return self

    def distances(self, X: np.ndarray) -> np.ndarray:
        """Distances of images to every reference, ``(n, n_references)``."""
        if self.references is None:
            raise RuntimeError("call fit() first")
        F = self.features(X)
        if self.metric == "chi2":
            return chi2_distance(F, self.references)
        return pairwise_distances(F, self.references, self.metric)

    def match(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Label of and distance to the nearest reference of every image (no threshold)."""
        D = self.distances(X)
        nearest = D.argmin(axis=1)
        return self.reference_labels[nearest], D[np.arange(len(D)), nearest]


def download_arcface(path: Path = ARCFACE_PATH, url: str = ARCFACE_URL) -> Path:
    """Download the ArcFace model (``w600k_mbf.onnx`` from InsightFace ``buffalo_sc``) once.

    Only the one model file is taken from the zip archive and written to ``path``; nothing
    else of the archive is extracted.

    Parameters
    ----------
    path : Path
        Where the model is stored (``models/buffalo_sc/w600k_mbf.onnx``).
    url : str
        Address of ``buffalo_sc.zip``.

    Returns
    -------
    Path
        ``path``.
    """
    path = Path(path)
    if path.is_file():
        return path
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    members = [m for m in archive.namelist() if Path(m).name == path.name]
    if not members:
        raise FileNotFoundError(f"{path.name} not found in {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(archive.read(members[0]))
    return path


class ArcFace:
    """ArcFace embeddings (InsightFace ``buffalo_sc`` / ``w600k_mbf``). COMPARISON ONLY.

    Every image is padded by 16 px, YuNet finds the 5 landmarks on a 2x upscaled copy, and
    our :func:`~eigenfaces.align.similarity_transform` maps them onto the 112 x 112 ArcFace
    template. If YuNet finds no face, the image is assumed to be a crop aligned to
    :data:`eigenfaces.config.TEMPLATE` (the mean landmarks of the AT&T faces), and those
    positions are used instead. The network sees ``(x · 255 − 127.5) / 127.5`` in 3 identical
    grey channels and returns a 512-d vector, normalised to length 1 here.

    Parameters
    ----------
    detector : YuNet, optional
        Face locator; a new :class:`~eigenfaces.yunet.YuNet` by default.
    model_path : Path
        The ONNX model; downloaded with :func:`download_arcface` if missing and ``download``
        is set.
    download : bool
        Allow the download (the only network access of the project).
    """

    def __init__(
        self,
        detector: YuNet | None = None,
        model_path: Path = ARCFACE_PATH,
        download: bool = True,
    ) -> None:
        try:
            import onnxruntime  # optional dependency: uv sync --extra arcface
        except ImportError as error:
            raise ImportError(
                "ArcFace needs onnxruntime: run `uv sync --extra arcface`"
            ) from error
        model_path = Path(model_path)
        if not model_path.is_file():
            if not download:
                raise FileNotFoundError(f"ArcFace model not found at {model_path}")
            download_arcface(model_path)
        self.detector = detector if detector is not None else YuNet()
        # load from bytes: like cv2, onnxruntime may fail on non-ASCII paths on Windows
        self.session = onnxruntime.InferenceSession(
            model_path.read_bytes(), providers=["CPUExecutionProvider"]
        )
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.batch_size = model_input.shape[0] if isinstance(model_input.shape[0], int) else 32
        self.n_missed = 0  # images in which YuNet found no face

    def align(self, image: np.ndarray) -> np.ndarray:
        """Return the face of an image aligned to the ArcFace template, ``(112, 112)`` in [0, 1]."""
        grey = to_grey(image)
        padded = np.pad(grey, ARCFACE_PADDING, mode="edge")
        faces = self.detector.detect(padded, upscale=ARCFACE_UPSCALE)
        if faces:
            landmarks = faces[0].landmarks
        else:  # assume a crop aligned to TEMPLATE, scaled to this image's size
            self.n_missed += 1
            scale = np.array([grey.shape[1] / config.CROP_SHAPE[1],
                              grey.shape[0] / config.CROP_SHAPE[0]])
            landmarks = config.TEMPLATE * scale + ARCFACE_PADDING
        M = similarity_transform(landmarks, ARCFACE_TEMPLATE)
        crop = cv2.warpAffine(
            padded,
            M,
            (ARCFACE_SIZE, ARCFACE_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.clip(crop, 0.0, 1.0)

    def __call__(self, images: np.ndarray) -> np.ndarray:
        """Embeddings of images (``(n, H, W)``, one image or rows of 112 x 92), ``(n, 512)``."""
        images = np.asarray(images, dtype=np.float64)
        pixels = config.CROP_SHAPE[0] * config.CROP_SHAPE[1]
        if images.ndim == 2 and images.shape[1] == pixels:
            images = images.reshape(-1, *config.CROP_SHAPE)
        elif images.ndim == 2:
            images = images[None]
        crops = np.stack([self.align(image) for image in images])
        blob = ((crops * 255.0 - 127.5) / 127.5).astype(np.float32)
        blob = np.repeat(blob[:, None], 3, axis=1)  # (n, 3, 112, 112), grey in every channel
        outputs = [
            self.session.run(None, {self.input_name: blob[i : i + self.batch_size]})[0]
            for i in range(0, len(blob), self.batch_size)
        ]
        E = np.concatenate(outputs).astype(np.float64)
        return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
