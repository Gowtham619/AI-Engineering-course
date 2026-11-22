from aicourse.simllm import SimLLM
from optimizer import Config, Scorer, split
from optimizer_solutions import all_part_combinations, honest_score, successive_halving, wording_search


def test_successive_halving_finds_a_good_prompt_for_fewer_calls():
    train, dev, _ = split(60, 80, 10)
    pool = {t.id: t for t in train}
    full, half = Scorer(SimLLM(), pool), Scorer(SimLLM(), pool)
    best = max(all_part_combinations(), key=lambda c: full(c, dev))
    found = successive_halving(half, all_part_combinations(), dev)
    assert len(all_part_combinations()) == 32 and half.calls <= 0.55 * full.calls
    assert full(found, dev) >= full(best, dev) - 0.05


def test_honest_score_and_wording_search():
    train, dev, _ = split(40, 40, 10)
    scorer = Scorer(SimLLM(), {t.id: t for t in train})
    a, b = honest_score(scorer, Config(), dev[:20], dev[20:])
    assert 0 <= a <= 1 and 0 <= b <= 1
    results = wording_search(scorer, Config(), dev[:20])
    assert len(results) == 3 and results[1][1] < results[0][1]       # "Return JSON." does not name the keys
