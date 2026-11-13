import numpy as np

from vectors_matrices_solutions import (analogy, most_similar, output_shape, parameter_count,
                                        remove_direction)


def test_output_shape():
    assert output_shape((3, 4), (4, 2)) == (3, 2)
    assert output_shape((3, 4), (3, 4)) is None
    assert output_shape((1, 768), (768, 3072)) == (1, 3072)


def test_most_similar():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [5.0, 1.0], [-1.0, 0.0]])
    assert most_similar(np.array([2.0, 0.0]), vectors, 2) == [0, 2]


def test_analogy():
    king, man, woman = np.array([5.0, 8.0]), np.array([1.0, 2.0]), np.array([1.0, 6.0])
    assert analogy(man, king, woman).tolist() == [5.0, 12.0]


def test_parameter_count():
    assert parameter_count([784, 128, 10]) == 784 * 128 + 128 + 128 * 10 + 10 == 101_770
    assert parameter_count([4]) == 0


def test_remove_direction():
    vectors = np.array([[3.0, 4.0], [1.0, -2.0]])
    cleaned = remove_direction(vectors, np.array([10.0, 0.0]))
    assert cleaned.tolist() == [[0.0, 4.0], [0.0, -2.0]]
    assert np.allclose(cleaned @ np.array([1.0, 0.0]), 0)
