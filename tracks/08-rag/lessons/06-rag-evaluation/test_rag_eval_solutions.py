from rag_eval import Record
from rag_eval_solutions import diagnose, power


def test_diagnose():
    r = lambda gold, reply, retrieved: Record("q", "single", "q", gold, (("a", "S"),), retrieved, reply)
    from aicourse.rag import Chunk
    hit = [Chunk("a#0", "a", "t", "A", "S")]
    assert diagnose(r("12 months", "It is 12 months.", hit)) == "correct"
    assert diagnose(r("12 months", "It is 9 months.", hit)) == "wrong answer, support retrieved"
    assert diagnose(r("12 months", "I don't know: x", [])) == "refused, support missing"
    assert diagnose(Record("q", "unanswerable", "q", None, (), [], "Blue.")) == "answered an unanswerable question"


def test_power_grows_with_n():
    a, b = [0.0] * 60 + [1.0] * 40, [1.0] * 30 + [0.0] * 30 + [1.0] * 40
    assert power(a, b, 20, trials=50) < power(a, b, 90, trials=50)
