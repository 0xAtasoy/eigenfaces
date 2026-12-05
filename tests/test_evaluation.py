import numpy as np

from eigenfaces.evaluation import (
    det_points,
    dev_test_split,
    one_standard_error_rule,
    open_set_rates,
    person_splits,
    stratified_folds,
)


def test_dev_test_split_is_stratified():
    labels = np.repeat(np.arange(5), 10)
    dev, test = dev_test_split(labels, 3, seed=0)
    assert np.all(np.bincount(labels[test]) == 3) and not np.any(dev & test)


def test_stratified_folds_cover_everything_once():
    labels = np.repeat(np.arange(4), 7)
    folds = stratified_folds(labels, 7, seed=0)
    assert sorted(np.concatenate(folds)) == list(range(len(labels)))
    assert all(len(np.unique(labels[f])) == 4 for f in folds)   # one image per person per fold


def test_one_standard_error_rule_prefers_simpler_model():
    mean, std, size = [0.90, 0.95, 0.96], [0.02, 0.02, 0.04], [10, 20, 40]
    assert one_standard_error_rule(mean, std, 4, size) == 1         # SE of best = 0.02


def test_person_splits_partition_everyone():
    for groups in person_splits(40, (20, 10, 10), n_repeats=3, seed=0):
        assert sorted(np.concatenate(groups)) == list(range(40))


def test_open_set_rates_and_det():
    known, correct = np.array([1.0, 2.0, 5.0]), np.array([True, False, True])
    strangers = np.array([3.0, 4.0, 6.0, 7.0])
    assert open_set_rates(known, correct, strangers, 3.5) == {"DIR": 1 / 3, "FAR": 0.25}
    far, miss = det_points(known, correct, strangers)
    assert far[-1] == 1.0 and np.isclose(miss[-1], 1 / 3)
