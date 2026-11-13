from complexity_solutions import PrefixSums, common_items_fast, fib_memo, fib_naive


def test_naive_fib_call_count_explodes():
    assert fib_naive(10) == (55, 177)
    assert fib_naive(20)[1] == 21_891
    # Each +1 to n multiplies the calls by about 1.6 (the golden ratio).
    assert 1.5 < fib_naive(20)[1] / fib_naive(19)[1] < 1.7


def test_memoized_fib_is_linear():
    assert fib_memo(10)[0] == 55
    assert fib_memo(20)[1] == 39       # 2n - 1 calls
    assert fib_memo(90)[0] == 2_880_067_194_370_816_120


def test_prefix_sums():
    sums = PrefixSums([3, 1, 4, 1, 5, 9])
    assert sums.range_sum(0, 6) == 23
    assert sums.range_sum(2, 5) == 10
    assert sums.range_sum(3, 3) == 0


def test_common_items_fast():
    assert common_items_fast([5, 1, 3, 9], [9, 5, 7]) == [5, 9]
    assert common_items_fast([], [1]) == []
