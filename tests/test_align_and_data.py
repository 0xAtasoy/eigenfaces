import json

import numpy as np
import pytest

from eigenfaces import config
from eigenfaces.align import similarity_transform, standardize, to_grey
from eigenfaces.data import load_att, read_roles


def test_similarity_transform_recovers_rotation_scale_shift():
    angle, scale, shift = np.radians(20), 1.7, np.array([5.0, -3.0])
    R = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    source = config.TEMPLATE
    target = source @ R.T + shift
    M = similarity_transform(source, target)
    assert np.allclose(M[:, :2], R) and np.allclose(M[:, 2], shift)


def test_standardize_rows():
    X = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    Z = standardize(X)
    assert np.allclose(Z[0].mean(), 0) and np.allclose(Z[0].std(), 1) and np.all(Z[1] == 0)


def test_to_grey_scales_uint8():
    assert to_grey(np.full((2, 2, 3), 255, np.uint8)).max() == 1.0


def test_read_roles(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert read_roles(tmp_path) == {"enrolled": ["a", "b"], "unknown": []}
    (tmp_path / "roles.json").write_text(json.dumps({"enrolled": ["a"], "unknown": ["b"]}))
    assert read_roles(tmp_path) == {"enrolled": ["a"], "unknown": ["b"]}


@pytest.mark.skipif(not (config.ATT_DIR / "s1" / "1.pgm").exists(), reason="AT&T data missing")
def test_att_loads_in_natural_order():
    images, labels = load_att()
    assert images.shape == (400, 112, 92) and labels[9] == 0 and labels[10] == 1
    assert 0.0 <= images.min() and images.max() <= 1.0
