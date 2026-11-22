import pytest

from aicourse.searchdata import load_benchmark


def test_more_dimensions_and_data_help():
    pytest.importorskip("torch")
    from embeddings_solutions import data_sweep, dimension_sweep, nearest_titles

    bench = load_benchmark()
    dims = dict(dimension_sweep(bench, dims=(8, 64), steps=200))
    assert dims[64] > dims[8]
    data = data_sweep(bench, fractions=(0.1, 1.0), steps=200)
    assert data[1][1] > data[0][1]
    from embeddings import train_biencoder
    titles = nearest_titles(bench, train_biencoder(bench, steps=150)[0], "firmware update", k=3)
    assert len(titles) == 3
