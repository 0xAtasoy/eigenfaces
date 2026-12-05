import numpy as np

from eigenfaces.eigenfaces import eigenfaces_direct, eigenfaces_gram, fit_eigenfaces


def _faces(n: int = 30, d: int = 50, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((n, d))


def test_small_matrix_trick_equals_direct_eigendecomposition():
    X = _faces()
    A = (X - X.mean(axis=0)).T
    U, lam = eigenfaces_gram(A)
    U_direct, lam_direct = eigenfaces_direct(A, len(lam))
    assert len(lam) == X.shape[0] - 1                       # at most M - 1 eigenfaces
    assert np.allclose(lam, lam_direct)
    assert np.allclose(np.abs(np.sum(U * U_direct, axis=0)), 1.0)


def test_eigenfaces_are_orthonormal():
    model = fit_eigenfaces(_faces(), 10)
    assert np.allclose(model.components.T @ model.components, np.eye(10))


def test_training_images_lie_in_face_space_with_all_components():
    X = _faces()
    model = fit_eigenfaces(X)
    assert np.allclose(model.distance_from_face_space(X), 0, atol=1e-9)
    assert np.allclose(model.reconstruct(model.project(X)), X)


def test_pythagoras_for_distance_from_face_space():
    X = _faces()
    model = fit_eigenfaces(X[:20], 5)
    Phi = X[20:] - model.mean
    eps = model.distance_from_face_space(X[20:])
    assert np.allclose(eps**2, np.sum(Phi**2, axis=1) - np.sum(model.project(X[20:])**2, axis=1))


def test_visible_projection_equals_projection_when_all_visible():
    X = _faces()
    model = fit_eigenfaces(X, 5)
    assert np.allclose(model.project_visible(X, np.ones(X.shape[1], bool)), model.project(X))
