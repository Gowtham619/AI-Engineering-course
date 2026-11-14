"""Solutions for lesson 5.7.

    uv run --group dl python tracks/05-transformers-and-llms/lessons/07-small-language-models/small_models_solutions.py
"""
from __future__ import annotations

from small_models import CascadeResult, cascade, run_experiment


# 1. The largest model a device can hold -------------------------------------------------------------------

def largest_model(ram_gb: float, bits: float = 4, usable: float = 0.75, reserve_gb: float = 1.0) -> float:
    """Parameters that fit in a fraction of the device's memory, leaving room for the KV cache and runtime."""
    return max(0.0, ram_gb * usable - reserve_gb) * 1e9 * 8 / bits


# 2. A router decides before calling anything ---------------------------------------------------------------

def router(send_to_large: list[bool], small_correct: list[bool], large_correct: list[bool],
           small_cost: float, large_cost: float = 1.0) -> CascadeResult:
    """Unlike a cascade, each request pays for exactly one model."""
    n = len(send_to_large)
    correct = sum(large if up else small for up, small, large in zip(send_to_large, small_correct, large_correct))
    share = sum(send_to_large) / n
    return CascadeResult(float("nan"), correct / n, share, (share * large_cost + (1 - share) * small_cost) / large_cost)


# 3. Is the small model's confidence trustworthy? -----------------------------------------------------------

def calibration(confidence: list[float], correct: list[bool], edges=(0.0, 0.3, 0.5, 0.7, 0.9, 1.0001)):
    """(low, high, count, mean confidence, accuracy) for each confidence band that has any examples."""
    rows = []
    for low, high in zip(edges, edges[1:]):
        members = [i for i, c in enumerate(confidence) if low <= c < high]
        if members:
            rows.append((low, min(high, 1.0), len(members), sum(confidence[i] for i in members) / len(members),
                         sum(correct[i] for i in members) / len(members)))
    return rows


# 4. Choose a threshold on one set, report on another --------------------------------------------------------

def split_evaluation(r: dict, target: float = 0.98) -> tuple[CascadeResult, CascadeResult]:
    """Pick the cheapest threshold on even-numbered questions; evaluate it on odd-numbered ones."""
    from small_models import cheapest_threshold

    part = lambda offset: {k: r[k][offset::2] for k in ("small_confidence", "small_correct", "large_correct")}
    tune, test = part(0), part(1)
    chosen = cheapest_threshold(**tune, target_accuracy=target, small_cost=r["small_cost"])
    return chosen, cascade(**test, threshold=chosen.threshold, small_cost=r["small_cost"])


if __name__ == "__main__":
    for device, ram in (("phone", 8), ("laptop", 16), ("laptop", 32), ("GPU", 24)):
        print(f"{device} with {ram} GB: up to {largest_model(ram) / 1e9:.0f}B parameters at 4 bits")

    r = run_experiment()
    by_kind = router([kind == "name" for kind in r["kind"]], r["small_correct"], r["large_correct"], r["small_cost"])
    print(f"\nrouter (names to the large model): accuracy {by_kind.accuracy:.1%}, cost {by_kind.cost:.2f}")
    middle = cascade(r["small_confidence"], r["small_correct"], r["large_correct"], 0.5, r["small_cost"])
    print(f"cascade at threshold 0.5:          accuracy {middle.accuracy:.1%}, cost {middle.cost:.2f}")

    print("\nsmall model's calibration:")
    for low, high, count, confidence, accuracy in calibration(r["small_confidence"], r["small_correct"]):
        print(f"  confidence {low:.1f}-{high:.1f}: {count:>3} questions, mean confidence {confidence:.2f}, accuracy {accuracy:.2f}")

    chosen, tested = split_evaluation(r)
    print(f"\nthreshold {chosen.threshold:.2f} chosen on half the questions: accuracy {chosen.accuracy:.1%} there, "
          f"{tested.accuracy:.1%} on the other half (cost {tested.cost:.2f})")
