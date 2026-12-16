"""Unit tests for the pure divergence metrics."""

import numpy as np
import pytest

from watermark_eval.metrics import (
    bleu_score,
    jaccard_distance,
    normalized_hamming_distance,
    pairwise_cosine_similarity,
)


@pytest.mark.parametrize(
    ("a_ids", "b_ids", "expected"),
    [
        ([1, 2, 3], [1, 2, 3], 0.0),  # identical
        ([1, 2, 3], [4, 5, 6], 1.0),  # all positions differ
        ([1, 2], [1, 2, 3], 1 / 3),  # shorter padded: only the pad position differs
        ([1, 2, 3], [3, 2, 1], 2 / 3),  # two of three positions differ
        ([], [], 0.0),  # both empty
        ([], [5, 5], 1.0),  # empty vs non-empty: all padded positions differ
    ],
)
def test_hamming_distance_parametrized(a_ids, b_ids, expected):
    assert normalized_hamming_distance(a_ids, b_ids) == pytest.approx(expected)


def test_hamming_distance_is_symmetric():
    a_ids, b_ids = [1, 2, 3, 4], [1, 9, 9, 4]

    forward = normalized_hamming_distance(a_ids, b_ids)
    backward = normalized_hamming_distance(b_ids, a_ids)

    assert forward == backward


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("the cat sat", "the cat sat", 0.0),  # identical
        ("the cat sat", "THE CAT SAT", 0.0),  # case-insensitive
        ("alpha beta", "gamma delta", 1.0),  # disjoint word sets
        ("a b", "b c", 2 / 3),  # one shared word of a three-word union
        ("", "", 0.0),  # both empty
    ],
)
def test_jaccard_distance_parametrized(a, b, expected):
    assert jaccard_distance(a, b) == pytest.approx(expected)


def test_bleu_score_identical_texts_is_100():
    text = "the quick brown fox jumps over the lazy dog"

    assert bleu_score(text, text) == pytest.approx(100.0)


def test_bleu_score_disjoint_texts_is_near_zero():
    reference = "one two three four five six"
    candidate = "seven eight nine ten eleven twelve"

    assert bleu_score(reference, candidate) < 1.0


def test_bleu_score_partial_overlap_is_between_zero_and_100():
    reference = "the quick brown fox jumps over the lazy dog"
    candidate = "the quick brown fox sleeps under the tall tree"

    score = bleu_score(reference, candidate)

    assert 0.0 < score < 100.0


@pytest.mark.parametrize(
    ("reference", "candidate"),
    [("", "some answer"), ("some answer", ""), ("   ", "some answer"), ("some answer", " \t ")],
)
def test_bleu_score_empty_input_is_zero(reference, candidate):
    assert bleu_score(reference, candidate) == 0.0


def test_cosine_similarity_parallel_rows_are_one():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([[3.0, 0.0], [0.0, 7.0]])

    similarities = pairwise_cosine_similarity(a, b)

    assert np.allclose(similarities, [1.0, 1.0])


def test_cosine_similarity_orthogonal_rows_are_zero():
    a = np.array([[1.0, 0.0]])
    b = np.array([[0.0, 5.0]])

    similarities = pairwise_cosine_similarity(a, b)

    assert np.allclose(similarities, [0.0])


def test_cosine_similarity_zero_row_is_zero_not_nan():
    a = np.array([[1.0, 2.0]])
    b = np.array([[0.0, 0.0]])

    similarities = pairwise_cosine_similarity(a, b)

    assert not np.isnan(similarities).any()
    assert np.allclose(similarities, [0.0])


def test_cosine_similarity_shape_mismatch_raises():
    a = np.ones((3, 4))
    b = np.ones((4, 4))

    with pytest.raises(ValueError, match="same shape"):
        pairwise_cosine_similarity(a, b)
