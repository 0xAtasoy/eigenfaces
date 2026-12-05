"""Evaluation: data splits, cross-validation, model choice and open-set rates.

Written with NumPy only. Closed-set recognition asks "which enrolled person is this?"; open-set
recognition also has to reject people who are not enrolled. Its two rates are

- the detection and identification rate ``DIR``: the share of known faces that are accepted
  (distance below the threshold) AND given the right name;
- the false accept rate ``FAR``: the share of strangers that are accepted.

A query is accepted if its distance is strictly below the threshold, as in
:mod:`eigenfaces.recognition`.
"""

from collections.abc import Callable, Sequence
from time import perf_counter

import numpy as np

from eigenfaces.recognition import threshold_at_far


def dev_test_split(
    labels: np.ndarray, n_test_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out ``n_test_per_class`` random images of every person as the test set.

    Parameters
    ----------
    labels : np.ndarray
        ``(n,)`` label of every image.
    n_test_per_class : int
        Test images per person (every person needs at least that many images).
    seed : int
        Seed of the random generator; the people are visited in sorted order.

    Returns
    -------
    dev : np.ndarray
        ``(n,)`` boolean mask of the development images (for fitting and choosing settings).
    test : np.ndarray
        ``(n,)`` boolean mask of the test images, the complement of ``dev``.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    test = np.zeros(len(labels), dtype=bool)
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        test[rng.choice(members, n_test_per_class, replace=False)] = True
    return ~test, test


def stratified_folds(labels: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """Split the images into folds that each hold about the same share of every person.

    The images of each person are shuffled and dealt to the folds in turn, starting at a random
    fold: ``fold = (position + offset) % n_folds``. A person with ``n_folds`` images has exactly
    one image in every fold; the random offset spreads the leftovers of uneven people.

    Parameters
    ----------
    labels : np.ndarray
        ``(n,)`` label of every image.
    n_folds : int
        Number of folds.
    seed : int
        Seed of the random generator; the people are visited in sorted order.

    Returns
    -------
    list of np.ndarray
        ``n_folds`` sorted index arrays; together they hold every index exactly once.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(labels), dtype=int)
    for label in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == label))
        offset = rng.integers(n_folds)
        fold_of[members] = (np.arange(len(members)) + offset) % n_folds
    return [np.flatnonzero(fold_of == fold) for fold in range(n_folds)]


def cross_validate(
    score: Callable[[np.ndarray, np.ndarray], float | np.ndarray],
    n_items: int,
    folds: Sequence[np.ndarray],
) -> np.ndarray:
    """Score a model on every fold after training it on all other folds.

    Parameters
    ----------
    score : callable
        ``score(train, test)`` with index arrays into the ``n_items`` items; returns a number
        or an array (for example the accuracy of many settings at once).
    n_items : int
        Number of items the folds index.
    folds : sequence of np.ndarray
        Index arrays of the folds (see :func:`stratified_folds`).

    Returns
    -------
    np.ndarray
        ``(n_folds, ...)`` the score of every fold.
    """
    results = []
    for fold in folds:
        held_out = np.zeros(n_items, dtype=bool)
        held_out[fold] = True
        results.append(np.asarray(score(np.flatnonzero(~held_out), np.flatnonzero(held_out))))
    return np.stack(results).astype(np.float64)


def one_standard_error_rule(
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
    n_folds: int,
    complexity: Sequence[float] | np.ndarray,
) -> int:
    """Choose the simplest setting that is not clearly worse than the best one.

    The best setting has the highest mean score; its standard error is ``std / sqrt(n_folds)``.
    Every setting whose mean lies within one standard error of the best is a candidate; of
    these the one with the smallest complexity wins, and among equally complex candidates the
    one with the higher mean (then the first one).

    Parameters
    ----------
    mean, std : array-like
        Mean and standard deviation of the score over the folds, one per setting.
    n_folds : int
        Number of folds.
    complexity : array-like
        Complexity of each setting (for example the number of eigenfaces).

    Returns
    -------
    int
        Index of the chosen setting.
    """
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    complexity = np.asarray(complexity, dtype=np.float64)
    best = int(np.argmax(mean))
    standard_error = std[best] / np.sqrt(n_folds)
    candidates = np.flatnonzero(mean >= mean[best] - standard_error - 1e-12)
    simplest = candidates[complexity[candidates] == complexity[candidates].min()]
    return int(simplest[np.argmax(mean[simplest])])


def person_splits(
    n_people: int, sizes: Sequence[int], n_repeats: int, seed: int
) -> list[tuple[np.ndarray, ...]]:
    """Random partitions of the people into groups (for example known / calibration / test).

    Parameters
    ----------
    n_people : int
        Number of people, labelled ``0 … n_people − 1``.
    sizes : sequence of int
        Size of every group; at most ``n_people`` together (the rest is left out).
    n_repeats : int
        Number of partitions.
    seed : int
        Seed of the random generator.

    Returns
    -------
    list of tuple of np.ndarray
        ``n_repeats`` partitions, each a tuple of sorted label arrays, one per group.
    """
    if sum(sizes) > n_people:
        raise ValueError(f"groups of sizes {tuple(sizes)} need more than {n_people} people")
    rng = np.random.default_rng(seed)
    bounds = np.cumsum(sizes)
    splits = []
    for _ in range(n_repeats):
        order = rng.permutation(n_people)
        splits.append(tuple(np.sort(g) for g in np.split(order[: bounds[-1]], bounds[:-1])))
    return splits


def open_set_rates(
    known_d: np.ndarray, known_correct: np.ndarray, stranger_d: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute the detection and identification rate and the false accept rate at a threshold.

    Parameters
    ----------
    known_d : np.ndarray
        Distance of every query of an enrolled person to its nearest reference.
    known_correct : np.ndarray
        Whether that nearest reference belongs to the right person.
    stranger_d : np.ndarray
        Distance of every stranger query to its nearest reference.
    threshold : float
        Queries with a distance strictly below it are accepted.

    Returns
    -------
    dict
        ``{"DIR": accepted and correct share of the known queries, "FAR": accepted share of
        the strangers}``.
    """
    known_d, stranger_d = np.asarray(known_d), np.asarray(stranger_d)
    accepted = known_d < threshold
    return {
        "DIR": float(np.mean(accepted & np.asarray(known_correct, dtype=bool))),
        "FAR": float(np.mean(stranger_d < threshold)),
    }


def det_points(
    known_d: np.ndarray, known_correct: np.ndarray, stranger_d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Open-set trade-off for every threshold (a DET curve).

    The thresholds are all observed distances plus ``inf``, in increasing order, so the false
    accept rate grows from (near) 0 to 1.

    Parameters
    ----------
    known_d, known_correct, stranger_d : np.ndarray
        As in :func:`open_set_rates`.

    Returns
    -------
    far : np.ndarray
        False accept rate at every threshold.
    miss : np.ndarray
        ``1 − DIR`` at every threshold: known faces rejected or given the wrong name.
    """
    known_d, stranger_d = np.asarray(known_d, dtype=np.float64), np.sort(stranger_d)
    correct_d = np.sort(known_d[np.asarray(known_correct, dtype=bool)])
    thresholds = np.append(np.unique(np.concatenate([known_d, stranger_d])), np.inf)
    # number of distances strictly below each threshold, via binary search in the sorted lists
    far = np.searchsorted(stranger_d, thresholds, side="left") / len(stranger_d)
    detected = np.searchsorted(correct_d, thresholds, side="left") / len(known_d)
    return far, 1.0 - detected


def calibrated_rates(
    known_d: np.ndarray,
    known_correct: np.ndarray,
    calibration_d: np.ndarray,
    stranger_d: np.ndarray,
    far: float,
) -> dict[str, float]:
    """Choose the threshold on one group of strangers, measure the rates on another.

    The threshold accepts at most a share ``far`` of the calibration strangers
    (:func:`~eigenfaces.recognition.threshold_at_far`); the false accept rate is then measured
    on different strangers, which is what a deployed system would see. Passing the same
    strangers twice gives the optimistic rates of a threshold tuned on the test data itself.

    Parameters
    ----------
    known_d, known_correct : np.ndarray
        As in :func:`open_set_rates`.
    calibration_d : np.ndarray
        Distances of the calibration strangers to their nearest reference.
    stranger_d : np.ndarray
        Distances of the test strangers to their nearest reference.
    far : float
        Target false accept rate.

    Returns
    -------
    dict
        ``{"DIR", "FAR", "threshold"}``: the rates on the test strangers and the threshold.
    """
    threshold = threshold_at_far(calibration_d, far)
    return {**open_set_rates(known_d, known_correct, stranger_d, threshold), "threshold": threshold}


def ms_per_query(
    function: Callable[[np.ndarray], object], queries: np.ndarray, n_queries: int = 20
) -> float:
    """Mean time in milliseconds to answer one query.

    ``function`` is called with one query at a time (a batch of one, ``queries[i : i + 1]``),
    as in a live demo; one untimed call first lets caches and lazy set-up settle.

    Parameters
    ----------
    function : callable
        For example ``recognizer.match``.
    queries : np.ndarray
        Queries along the first axis.
    n_queries : int
        Number of queries to time (the first ones).

    Returns
    -------
    float
        Milliseconds per query.
    """
    n = min(n_queries, len(queries))
    if n == 0:
        raise ValueError("need at least one query")
    function(queries[:1])  # warm-up
    start = perf_counter()
    for i in range(n):
        function(queries[i : i + 1])
    return 1e3 * (perf_counter() - start) / n
