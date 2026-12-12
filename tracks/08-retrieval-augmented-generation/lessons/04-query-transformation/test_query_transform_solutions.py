from aicourse.docset import load_docset
from aicourse.reader import SimReader
from query_transform import build, evaluate
from query_transform_solutions import route, routed_run, sign_test


def test_route_and_sign_test():
    assert route("which is heavier, the Nova phone or the Atlas watch") == "compare"
    assert route("what is the weight of the product that uses the same charger as the Nova phone") == "multi"
    assert route("what warranty does the Nova phone come with") == "simple"
    assert sign_test(0, 0) == 1.0 and abs(sign_test(0, 5) - 0.0625) < 1e-9


def test_routing_beats_baseline_at_small_extra_cost():
    ds = load_docset()
    r = evaluate(ds.questions, routed_run, build(ds), SimReader())
    assert r["all"]["accuracy"] > 0.95 and r["calls"] < 1.3
