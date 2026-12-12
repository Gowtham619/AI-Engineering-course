import numpy as np

from aicourse.embedder import CourseEmbedder
from aicourse.searchdata import load_benchmark
from hybrid import by_type, dense_results, keyword_results
from hybrid_solutions import CODE, Truncated, routed


def test_truncated_model_and_routing():
    model = CourseEmbedder.load()
    v = Truncated(model, 16).encode(["battery life"])
    assert v.shape == (1, 16) and np.isclose(np.linalg.norm(v), 1)
    bench = load_benchmark()
    test = bench.queries["test"][:240]
    kw, dn = keyword_results(bench, test), dense_results(bench, test, model)
    assert by_type(bench, routed(kw, dn, test, 0.0, 1.0), test)["keyword"] == by_type(bench, dn, test)["keyword"]
    assert CODE.search("battery of the LU-7064") and not CODE.search("battery of the Lumen laptop")
