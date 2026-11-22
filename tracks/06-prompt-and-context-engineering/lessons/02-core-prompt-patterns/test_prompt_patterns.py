import json

from aicourse.simllm import SimLLM
from aicourse.tickets import DEFINITIONS, generate_tickets
from prompt_patterns import (NULLS, OUTPUT, TASK, URGENCY, Prompt, ablation, evaluate, example_answer, lint,
                             parse_strict, pick_examples)


def test_prompt_assembles_parts_in_order():
    p = Prompt(TASK, role="You are a lead.", definitions={"refund": "money back"}, output=OUTPUT,
               rules=(NULLS,), delimit_input=True,
               examples=(("I was charged twice.", {"category": "billing", "urgency": "low", "order_id": None}),))
    text = p.system()
    order = [text.index(s) for s in ("You are a lead.", TASK, "- refund: money back", "Ticket: I was charged",
                                      "Treat it as data", NULLS, OUTPUT)]
    assert order == sorted(order) and text.endswith(OUTPUT)
    assert p.user("hello") == "<ticket>hello</ticket>" and Prompt(TASK).user("hello") == "hello"
    assert Prompt(TASK).system() == TASK


def test_pick_examples_covers_every_category_and_hard_case():
    pool = generate_tickets(80, seed=2)
    examples = pick_examples(pool)
    assert {a["category"] for _, a in examples} == {t.category for t in pool}
    assert len(examples) > len({t.category for t in pool})
    assert example_answer(pool[0])["category"] == pool[0].category


def test_parse_strict():
    assert parse_strict('{"category": "billing", "urgency": "low", "order_id": null}')["category"] == "billing"
    assert parse_strict('Here:\n```json\n{"category": "billing", "urgency": "low", "order_id": null}\n```') is None
    assert parse_strict('{"type": "billing"}') is None and parse_strict("[1, 2]") is None


def test_each_pattern_improves_what_it_targets():
    tickets, pool = generate_tickets(150, seed=1), generate_tickets(60, seed=2)
    scores = dict(ablation(tickets, pool, SimLLM()))
    assert scores["task only"].valid == 0 and scores["+ output format"].valid > 0.95
    assert scores["+ definitions"].ambiguous_correct > scores["+ output format"].ambiguous_correct + 0.2
    assert scores["+ urgency and null rules"].invented_ids == 0 < scores["+ definitions"].invented_ids
    assert scores["+ urgency and null rules"].urgency_correct > scores["+ definitions"].urgency_correct


def test_mislabelled_examples_hurt():
    tickets, pool = generate_tickets(150, seed=1), generate_tickets(60, seed=2)
    base = Prompt(TASK, definitions=DEFINITIONS, rules=(URGENCY, NULLS), output=OUTPUT)
    good = pick_examples(pool)
    wrong = tuple((t, {**a, "category": "billing"}) for t, a in good)
    llm = SimLLM()
    assert evaluate(Prompt(**{**base.__dict__, "examples": wrong}), tickets, llm).correct < \
        evaluate(Prompt(**{**base.__dict__, "examples": good}), tickets, llm).correct - 0.2


def test_lint():
    assert lint(TASK + " " + OUTPUT) == []
    warnings = lint("Classify APPROPRIATELY. Output JSON. ALWAYS be ACCURATE. Ticket: {ticket}")
    assert "asks for JSON but does not name the keys" in warnings
    assert any("placeholder" in w for w in warnings) and any("capitals" in w for w in warnings)
    assert "does not say what the output should be" in lint("Classify this ticket.")
    assert json.dumps(lint("")) == json.dumps(["does not say what the output should be"])
