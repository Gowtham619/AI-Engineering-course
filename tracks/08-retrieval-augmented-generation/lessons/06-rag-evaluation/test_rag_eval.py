import pytest

from aicourse.docset import load_docset
from aicourse.rag import Chunk, Retriever, guide_chunks
from aicourse.reader import SimReader
from rag_eval import (Record, bootstrap_ci, context_precision, context_recall, gate, names_a_product, paired_bootstrap,
                      reciprocal_rank, run_pipeline, summarize, synthetic_questions)

DS = load_docset()


def chunk(doc, section):
    return Chunk(f"{doc}#{section}", doc, "text", f"{doc} guide", section)


def test_retrieval_metrics_by_hand():
    r = Record("q", "multi", "q", "x", (("a", "S"), ("b", "T")), [chunk("c", "S"), chunk("a", "S"), chunk("d", "T")], "x")
    assert context_recall(r) == 0.5 and abs(context_precision(r) - 1 / 3) < 1e-9 and reciprocal_rank(r) == 0.5
    assert context_recall(Record("q", "unanswerable", "q", None, (), [], "")) is None


def test_bootstrap():
    lo, hi = bootstrap_ci([1.0] * 80 + [0.0] * 20)
    assert lo < 0.8 < hi and hi - lo < 0.2
    assert paired_bootstrap([0.0] * 50, [1.0] * 50) == 0.0 and paired_bootstrap([1.0] * 50, [0.0] * 50) == 1.0


@pytest.fixture(scope="module")
def setup():
    return Retriever(guide_chunks(DS)), SimReader()


def test_summary_and_gate(setup):
    retriever, llm = setup
    kinds = ("all", "single", "compare", "unanswerable")
    good = summarize(run_pipeline(DS.questions, retriever, llm, 5), kinds)
    assert good["single"]["context recall"] > 0.95 and not gate(good)
    bad = summarize(run_pipeline(DS.questions, retriever, llm, 5, "Cite the sources you use like [1]."), kinds)
    assert any("unanswerable" in f for f in gate(bad))


def test_synthetic_questions_need_filtering():
    synthetic = synthetic_questions(guide_chunks(DS))
    assert len(synthetic) > 100 and all("how many" in q.text for q in synthetic)
    assert 0 < sum(not names_a_product(q) for q in synthetic) < len(synthetic)
