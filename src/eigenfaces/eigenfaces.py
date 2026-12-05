"""Face space (Turk & Pentland, 1991): eigenfaces, projection, distance from face space.

Written with NumPy only. Notation of the paper:

- ``Γ_n``: a face image as a vector of ``D`` pixels; ``Ψ``: the mean face (Eq. 1);
- ``Φ_n = Γ_n − Ψ``: a centred face; ``A = [Φ_1 … Φ_M]`` (``D x M``, faces as COLUMNS);
- ``C = A Aᵀ / M``: the covariance matrix (``D x D``); its eigenvectors ``u_k`` are the
  eigenfaces, its eigenvalues ``λ_k`` the variance of the faces along them;
- ``ω_k = u_kᵀ (Γ − Ψ)``: the weights of a face (Eq. 7); ``Φ_f = Σ ω_k u_k``: its projection
  onto face space; ``ε = ‖Φ − Φ_f‖``: its distance from face space (Eq. 9).

Elsewhere in the project images are ROWS of a matrix ``X`` (``n x D``), so ``A = (X − Ψ)ᵀ``.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np


def eigenfaces_gram(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Eigenfaces with the paper's small-matrix trick (Eq. 3-6).

    The covariance matrix ``C = A Aᵀ / M`` is ``D x D`` (10,304 x 10,304 for 112 x 92 images),
    far too big to decompose directly. The trick decomposes the small ``M x M`` matrix
    ``L = Aᵀ A`` instead (``L_mn = Φ_mᵀ Φ_n``). If ``v`` is an eigenvector of ``L``,

    ``L v = μ v  =>  A Aᵀ (A v) = μ (A v)  =>  C (A v) = (μ / M) (A v)``,

    so ``A v`` is an eigenvector of ``C`` with eigenvalue ``λ = μ / M``. Its length is
    ``‖A v‖ = sqrt(vᵀ Aᵀ A v) = sqrt(μ)`` (``v`` has unit length), hence the unit eigenface is
    ``u = A v / sqrt(μ)``, a linear combination of the training faces (Eq. 6).

    The ``M`` centred faces sum to zero, so ``C`` has at most ``M − 1`` non-zero eigenvalues.
    Eigenvalues ``μ <= tol * μ_max`` are numerically zero; they are dropped BEFORE the square
    root, because dividing by the square root of (almost) zero would only amplify rounding
    errors into meaningless "eigenfaces".

    Parameters
    ----------
    A : np.ndarray
        ``(D, M)`` centred images as columns.
    tol : float
        Relative threshold below which an eigenvalue of ``L`` counts as zero.

    Returns
    -------
    U : np.ndarray
        ``(D, K)`` eigenfaces as orthonormal columns, largest eigenvalue first (``K <= M − 1``).
    lam : np.ndarray
        ``(K,)`` eigenvalues of ``C`` (``μ / M``), in descending order.
    """
    A = np.asarray(A, dtype=np.float64)
    M = A.shape[1]
    L = A.T @ A  # (M, M)
    mu, V = np.linalg.eigh(L)  # ascending order, orthonormal eigenvectors v
    order = np.argsort(mu)[::-1]
    mu, V = mu[order], V[:, order]
    threshold = tol * mu[0] if len(mu) else 0.0  # mu[0] = μ_max
    keep = (mu > threshold) & (mu > 0)
    mu, V = mu[keep], V[:, keep]
    U = (A @ V) / np.sqrt(mu)  # u_l = A v_l / ‖A v_l‖ with ‖A v_l‖ = sqrt(μ_l)
    return U, mu / M


def eigenfaces_direct(A: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Eigenfaces from the full ``D x D`` covariance matrix ``C = A Aᵀ / M`` (no trick).

    Only feasible for small ``D``; used to verify :func:`eigenfaces_gram`.

    Parameters
    ----------
    A : np.ndarray
        ``(D, M)`` centred images as columns.
    n_components : int
        Number of eigenfaces to return.

    Returns
    -------
    U : np.ndarray
        ``(D, n_components)`` orthonormal eigenvectors of ``C``, largest eigenvalue first.
    lam : np.ndarray
        ``(n_components,)`` eigenvalues of ``C`` in descending order.
    """
    A = np.asarray(A, dtype=np.float64)
    C = A @ A.T / A.shape[1]
    lam, U = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1][:n_components]
    return U[:, order], lam[order]


@dataclass(frozen=True, eq=False)
class EigenfaceModel:
    """A face space: the mean face and the eigenfaces that span it.

    Attributes
    ----------
    mean : np.ndarray
        ``(D,)`` mean face ``Ψ``.
    components : np.ndarray
        ``(D, k)`` eigenfaces ``u_1 … u_k`` as orthonormal columns, largest eigenvalue first.
    eigenvalues : np.ndarray
        ``(k,)`` eigenvalues ``λ_1 >= … >= λ_k`` of the covariance matrix.
    """

    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray

    @property
    def n_components(self) -> int:
        """Number of eigenfaces ``k`` (the paper's ``M'``)."""
        return self.components.shape[1]

    def truncate(self, k: int) -> Self:
        """Return the face space of the first ``k`` eigenfaces (largest eigenvalues).

        Parameters
        ----------
        k : int
            Number of eigenfaces to keep, ``0 <= k <= n_components``.

        Returns
        -------
        EigenfaceModel
            Model with the same mean and the first ``k`` eigenfaces.
        """
        if not 0 <= k <= self.n_components:
            raise ValueError(f"k must be between 0 and {self.n_components}, got {k}")
        return type(self)(self.mean, self.components[:, :k], self.eigenvalues[:k])

    def project(self, X: np.ndarray) -> np.ndarray:
        """Weights of faces in face space, ``ω_k = u_kᵀ (Γ − Ψ)`` (Eq. 7).

        Parameters
        ----------
        X : np.ndarray
            One face as a row ``(D,)`` or faces as rows ``(n, D)``.

        Returns
        -------
        np.ndarray
            ``(k,)`` or ``(n, k)`` weights ``Ω``.
        """
        return (np.asarray(X, dtype=np.float64) - self.mean) @ self.components

    def reconstruct(self, W: np.ndarray) -> np.ndarray:
        """Faces rebuilt from their weights, ``Ψ + Σ ω_k u_k``.

        Parameters
        ----------
        W : np.ndarray
            ``(k,)`` or ``(n, k)`` weights.

        Returns
        -------
        np.ndarray
            ``(D,)`` or ``(n, D)`` reconstructed faces.
        """
        return self.mean + np.asarray(W, dtype=np.float64) @ self.components.T

    def distance_from_face_space(self, X: np.ndarray) -> np.ndarray:
        """Distance from face space, ``ε = ‖Φ − Φ_f‖`` with ``Φ_f = U Uᵀ Φ`` (Eq. 9).

        Parameters
        ----------
        X : np.ndarray
            One image as a row ``(D,)`` or images as rows ``(n, D)``.

        Returns
        -------
        np.ndarray
            ``ε`` per image: a scalar array for one row, ``(n,)`` for many.
        """
        Phi = np.asarray(X, dtype=np.float64) - self.mean
        Phi_f = (Phi @ self.components) @ self.components.T
        return np.linalg.norm(Phi - Phi_f, axis=-1)

    def project_visible(self, X: np.ndarray, visible: np.ndarray) -> np.ndarray:
        """Weights from the visible pixels only ("gappy" projection, Everson & Sirovich 1995).

        When part of a face is hidden (for example by a hand or the image border), Eq. 7 would
        treat the hidden pixels as real values. Instead we find the weights whose
        reconstruction fits the visible pixels best, by least squares on the rows of ``U`` that
        belong to visible pixels: ``min_ω ‖U[visible] ω − Φ[visible]‖``. With all pixels visible
        this equals :meth:`project`, because the eigenfaces are orthonormal.

        Parameters
        ----------
        X : np.ndarray
            One image as a row ``(D,)`` or images as rows ``(n, D)``.
        visible : np.ndarray
            ``(D,)`` boolean mask of the visible pixels (the same for every row).

        Returns
        -------
        np.ndarray
            ``(k,)`` or ``(n, k)`` weights.
        """
        visible = np.asarray(visible, dtype=bool)
        if visible.shape != self.mean.shape:
            raise ValueError(f"visible must have shape {self.mean.shape}, got {visible.shape}")
        Phi = np.asarray(X, dtype=np.float64) - self.mean
        rows = np.atleast_2d(Phi)
        W = np.linalg.lstsq(self.components[visible], rows[:, visible].T, rcond=None)[0].T
        return W[0] if Phi.ndim == 1 else W


def fit_eigenfaces(X: np.ndarray, n_components: int | None = None) -> EigenfaceModel:
    """Build a face space from training faces with the small-matrix trick.

    Parameters
    ----------
    X : np.ndarray
        ``(M, D)`` training faces as rows.
    n_components : int, optional
        Number of eigenfaces ``M'`` to keep; all non-zero ones (at most ``M − 1``) by default.

    Returns
    -------
    EigenfaceModel
        Mean face, eigenfaces and eigenvalues.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or len(X) < 2:
        raise ValueError(f"need at least 2 faces as rows of a 2-D array, got shape {X.shape}")
    mean = X.mean(axis=0)  # Ψ (Eq. 1)
    U, lam = eigenfaces_gram((X - mean).T)  # A = [Φ_1 … Φ_M]
    if n_components is not None:
        if not 0 <= n_components <= len(lam):
            raise ValueError(f"n_components must be between 0 and {len(lam)}, got {n_components}")
        U, lam = U[:, :n_components], lam[:n_components]
    return EigenfaceModel(mean, U, lam)
