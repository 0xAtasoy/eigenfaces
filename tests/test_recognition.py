import numpy as np
import pytest

from eigenfaces.recognition import (
    NOT_A_FACE,
    UNKNOWN,
    EigenfaceRecognizer,
    pairwise_distances,
    threshold_at_far,
)


def _people(seed: int = 0):
    rng = np.random.default_rng(seed)
    centres = rng.random((3, 64))
    y = np.repeat(np.array(["a", "b", "c"]), 8)
    X = centres[np.searchsorted(["a", "b", "c"], y)] + 0.02 * rng.normal(size=(24, 64))
    return X, y


def test_pairwise_distances():
    A, B = np.array([[3.0, 4.0]]), np.array([[0.0, 0.0], [6.0, 8.0]])
    assert np.allclose(pairwise_distances(A, B, "euclidean"), [[5.0, 5.0]])
    assert np.allclose(pairwise_distances(A, B[1:], "cosine"), [[0.0]])
    with pytest.raises(ValueError):
        pairwise_distances(A, B, "manhattan")


def test_threshold_at_far_accepts_at_most_target_share():
    d = np.arange(100, dtype=float)
    t = threshold_at_far(d, 0.05)
    assert np.mean(d < t) == 0.05


@pytest.mark.parametrize("rule", ["centroid", "1nn"])
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_recognizes_enrolled_people(rule, metric):
    X, y = _people()
    model = EigenfaceRecognizer(5, metric, rule, standardize=True).fit(X[::2], y[::2])
    assert np.all(model.match(X[1::2])[0] == y[1::2])


def test_four_cases_and_calibration():
    X, y = _people()
    enrolled = y != "c"
    model = EigenfaceRecognizer(5, "euclidean", "centroid", standardize=False)
    model.fit(X[enrolled], y[enrolled])
    theta = model.calibrate([model.match(X[~enrolled])[1]], far=0.0)
    assert theta <= model.match(X[~enrolled])[1].min()
    assert all(p.label == UNKNOWN for p in model.predict(X[~enrolled]))
    model.theta_face = 1e-6
    assert all(p.label == NOT_A_FACE for p in model.predict(X[enrolled]))


def test_impostor_distances_use_other_people_only():
    X, y = _people()
    model = EigenfaceRecognizer(5, "cosine", "1nn").fit(X, y)
    impostor = model.impostor_distances(X, y)
    genuine = model.match(X)[1]
    assert len(impostor) == len(X) and impostor.min() > genuine.max()


def test_genuine_distances_skip_neighbouring_frames_and_lower_theta():
    X, y = _people()
    model = EigenfaceRecognizer(5, "cosine", "1nn").fit(X, y)
    genuine = model.genuine_distances(X, y, gap=1)
    assert len(genuine) == len(X) and np.all(genuine > 0)
    strangers = np.full(50, 0.9)
    loose = model.calibrate([strangers], far=0.01)
    strict = model.calibrate([strangers], far=0.01, genuine=genuine)
    assert np.isclose(strict, np.sqrt(loose * np.percentile(genuine, 95))) and strict < loose
