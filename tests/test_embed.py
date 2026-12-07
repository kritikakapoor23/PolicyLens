import math

from policylens.embed import cosine, top_k


def test_cosine_identical_vectors_is_one():
    assert math.isclose(cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)


def test_cosine_orthogonal_vectors_is_zero():
    assert math.isclose(cosine([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-9)


def test_cosine_opposite_vectors_is_minus_one():
    assert math.isclose(cosine([1.0, 0.0], [-1.0, 0.0]), -1.0)


def test_cosine_ignores_vector_length():
    assert math.isclose(cosine([1.0, 1.0], [5.0, 5.0]), 1.0)


def test_top_k_orders_by_similarity():
    docs = [[0.0, 1.0], [1.0, 0.1], [1.0, 0.0]]
    result = top_k([1.0, 0.0], docs, k=2)
    assert [i for i, _ in result] == [2, 1]
