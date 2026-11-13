import numpy as np
import pytest

from vectors_matrices import (angle_degrees, cosine_similarity, dot, embedding_lookup,
                              euclidean_distance, linear_layer, matmul, norm, project, rotation,
                              scaling)

A = np.array([3.0, 4.0])
B = np.array([4.0, 3.0])


def test_dot_and_norm():
    assert dot(A, B) == 24
    assert norm(A) == 5 and norm(np.array([1.0, 2.0, 2.0])) == 3


def test_cosine_similarity_worked_example():
    assert cosine_similarity(A, B) == pytest.approx(0.96)
    assert cosine_similarity(A, 10 * A) == pytest.approx(1.0)    # length does not matter
    assert cosine_similarity(A, -A) == pytest.approx(-1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 5.0])) == 0


def test_angle_and_distance():
    assert angle_degrees(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(90)
    assert angle_degrees(np.array([1.0, 0.0]), np.array([1.0, 1.0])) == pytest.approx(45)
    assert euclidean_distance(A, B) == pytest.approx(2 ** 0.5)


def test_for_unit_vectors_distance_and_cosine_rank_identically():
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(50, 8))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    query = vectors[0]
    by_cosine = sorted(range(1, 50), key=lambda i: -cosine_similarity(query, vectors[i]))
    by_distance = sorted(range(1, 50), key=lambda i: euclidean_distance(query, vectors[i]))
    assert by_cosine == by_distance


def test_projection():
    shadow = project(np.array([3.0, 4.0]), np.array([1.0, 0.0]))
    assert shadow.tolist() == [3.0, 0.0]
    leftover = np.array([3.0, 4.0]) - shadow
    assert dot(leftover, np.array([1.0, 0.0])) == 0     # what is left is perpendicular


def test_matmul_matches_numpy_and_checks_shapes():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
    assert matmul(a, b).shape == (3, 2)
    assert np.allclose(matmul(a, b), a @ b)
    with pytest.raises(ValueError):
        matmul(b, a[:, :3])


def test_matrix_multiplication_is_not_commutative_but_composes():
    rotate, stretch = rotation(90), scaling(2, 1)
    assert not np.allclose(rotate @ stretch, stretch @ rotate)
    v = np.array([1.0, 0.0])
    # Applying stretch then rotate is the same as applying the single matrix rotate @ stretch.
    assert np.allclose(rotate @ (stretch @ v), (rotate @ stretch) @ v)
    assert np.allclose(rotate @ v, [0.0, 1.0])


def test_rotation_preserves_length_and_angles():
    r = rotation(37)
    assert norm(r @ A) == pytest.approx(norm(A))
    assert cosine_similarity(r @ A, r @ B) == pytest.approx(cosine_similarity(A, B))
    assert np.allclose(r.T @ r, np.eye(2))    # an orthogonal matrix: its transpose undoes it


def test_linear_layer_shapes_and_values():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])      # batch of 2, 3 inputs
    weights = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # 3 inputs -> 2 outputs
    bias = np.array([10.0, 20.0])
    out = linear_layer(x, weights, bias)
    assert out.shape == (2, 2)
    assert out.tolist() == [[14.0, 25.0], [10.0, 20.0]]


def test_embedding_lookup_selects_rows():
    table = np.arange(12.0).reshape(4, 3)
    assert embedding_lookup(table, [2, 0, 2]).tolist() == [[6, 7, 8], [0, 1, 2], [6, 7, 8]]
