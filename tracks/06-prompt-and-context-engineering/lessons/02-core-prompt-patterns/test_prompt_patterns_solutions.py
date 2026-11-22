from aicourse.simllm import SimLLM
from aicourse.tickets import generate_tickets
from prompt_patterns import OUTPUT, TASK, Prompt
from prompt_patterns_solutions import mcnemar, outcomes, prompt_diff, random_examples


def test_outcomes_and_mcnemar():
    tickets = generate_tickets(40, seed=1)
    bare, formatted = outcomes(Prompt(TASK), tickets, SimLLM()), outcomes(Prompt(TASK, output=OUTPUT), tickets, SimLLM())
    assert len(bare) == 40 and not any(bare) and sum(formatted) > 25
    assert mcnemar(bare, formatted) < 1e-6 and mcnemar(bare, bare) == 1.0


def test_random_examples_and_diff():
    pool = generate_tickets(30, seed=2)
    assert len(random_examples(pool, 5)) == 5 and random_examples(pool, 5) == random_examples(pool, 5)
    diff = prompt_diff("a\nb", "a\nc")
    assert "-b" in diff and "+c" in diff and diff.startswith("--- prompt v1")
