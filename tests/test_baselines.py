import numpy as np

from eigenfaces.baselines import FeatureMatcher, Fisherfaces, chi2_distance, lbp_histograms


def test_lbp_histograms_are_normalised_per_cell():
    rng = np.random.default_rng(0)
    images = np.round(rng.random((2, 32, 24)) * 255) / 255
    features = lbp_histograms(images, grid=(4, 3))
    assert features.shape == (2, 12 * 59)
    assert np.allclose(features.reshape(2, 12, 59).sum(axis=2), 1.0)


def test_chi2_distance_zero_diagonal_and_symmetric():
    H = np.random.default_rng(1).random((3, 10))
    D = chi2_distance(H, H)
    assert np.allclose(np.diag(D), 0) and np.allclose(D, D.T)


def test_fisherfaces_separate_classes():
    rng = np.random.default_rng(2)
    centres = rng.random((4, 64))
    y = np.repeat(np.arange(4), 6)
    X = centres[y] + 0.05 * rng.normal(size=(24, 64))
    matcher = FeatureMatcher(Fisherfaces("auto"), "centroid", "euclidean").fit(X[::2], y[::2])
    assert np.mean(matcher.match(X[1::2])[0] == y[1::2]) == 1.0
    assert Fisherfaces("auto").fit(X, y).transform(X).shape == (24, 3)
