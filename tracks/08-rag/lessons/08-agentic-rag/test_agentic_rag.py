import json

import pytest

from aicourse.docset import load_docset
from aicourse.rag import Retriever, guide_chunks
from aicourse.reader import SimReader
from aicourse.tooluse import run_tool_loop
from agentic_rag import (SYSTEM, Policy, SimRAGAgent, Toolbox, agentic, evaluate, hard_questions, misspell, single_shot)

DS = load_docset()


@pytest.fixture(scope="module")
def toolbox():
    return Toolbox(DS, Retriever(guide_chunks(DS)))


def tool_calls(result):
    return [(b["name"], b["input"]) for m in result.messages if m["role"] == "assistant" for b in m["content"] if b["type"] == "tool_use"]


def test_tools_have_schemas_and_work(toolbox):
    tools = {t.name: t for t in toolbox.tools()}
    assert set(tools) == {"search_docs", "list_products", "query_products"}
    assert tools["query_products"].input_schema["properties"]["field"]["enum"][0] == "weight"
    rows = json.loads(tools["query_products"].function(field="weight", kind="camera"))
    assert len(rows) == sum(g.product.endswith("camera") for g in DS.guides.values())
    assert [r[1] for r in rows] == sorted((r[1] for r in rows), reverse=True)
    assert len(json.loads(tools["search_docs"].function(query="warranty of the Nova phone"))) == 3


def test_misspell_and_question_set():
    assert misspell("Nova phone") == "Nvoa phone"
    qs = hard_questions(DS)
    assert len(qs) == 178 and sum(q.kind == "typo" for q in qs) == 20 and sum(q.kind == "aggregate" for q in qs) == 16


def test_agent_hops_for_multi_hop(toolbox):
    q = next(q for q in DS.questions if q.kind == "multi")
    result = run_tool_loop(SimRAGAgent(Policy(early_stop=0.0)), SYSTEM, q.text, toolbox.tools())
    calls = tool_calls(result)
    assert [name for name, _ in calls] == ["search_docs", "search_docs"] and "same charger" not in calls[1][1]["query"]
    assert q.answer in result.answer


def test_agent_corrects_typos_and_uses_the_table(toolbox):
    typo = next(q for q in hard_questions(DS) if q.kind == "typo")
    names = [n for n, _ in tool_calls(run_tool_loop(SimRAGAgent(), SYSTEM, typo.text, toolbox.tools()))]
    assert names == ["search_docs", "list_products", "search_docs"]
    agg = run_tool_loop(SimRAGAgent(), SYSTEM, "which product is the heaviest of all", toolbox.tools())
    assert [n for n, _ in tool_calls(agg)] == ["query_products"]


def test_agent_beats_single_shot_where_it_should(toolbox):
    qs = hard_questions(DS)
    base = evaluate(qs, lambda t: single_shot(t, toolbox, SimReader()), toolbox)
    agent = evaluate(qs, lambda t: agentic(t, toolbox, SimRAGAgent()), toolbox)
    for kind in ("multi", "typo", "aggregate"):
        assert agent[kind]["accuracy"] > base[kind]["accuracy"] + 0.5
    assert agent["single"]["accuracy"] >= base["single"]["accuracy"] - 0.02 and agent["all"]["calls"] < 2
