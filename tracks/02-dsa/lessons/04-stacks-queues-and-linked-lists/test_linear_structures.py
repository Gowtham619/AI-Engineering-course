import pytest

from linear_structures import (MinStack, Node, RecentWindow, evaluate_rpn, from_list, has_cycle,
                               merge_sorted_lists, middle, next_greater, reverse, to_list,
                               valid_brackets)


@pytest.mark.parametrize("text, expected", [
    ("()[]{}", True), ("{[()]}", True), ("(]", False), ("([)]", False), ("((", False),
    (")", False), ("", True), ('{"a": [1, 2, {"b": 3}]}', True), ('{"a": [1, 2}', False),
])
def test_valid_brackets(text, expected):
    assert valid_brackets(text) is expected


def test_evaluate_rpn():
    assert evaluate_rpn(["2", "3", "+", "4", "*"]) == 20
    assert evaluate_rpn(["10", "4", "-"]) == 6        # order matters: 10 - 4
    assert evaluate_rpn(["7"]) == 7
    for bad in (["+"], ["1", "2"], []):
        with pytest.raises(ValueError):
            evaluate_rpn(bad)


def test_next_greater():
    assert next_greater([2, 1, 5, 3, 4]) == [5, 5, None, 4, None]
    assert next_greater([3, 2, 1]) == [None, None, None]
    assert next_greater([]) == []


def test_min_stack():
    stack = MinStack()
    for value in (5, 3, 7, 3, 1):
        stack.push(value)
    assert stack.minimum() == 1
    assert stack.pop() == 1 and stack.minimum() == 3
    assert stack.pop() == 3 and stack.minimum() == 3   # the earlier 3 is still there
    stack.pop(), stack.pop()
    assert stack.minimum() == 5 and len(stack) == 1


def test_recent_window_keeps_only_the_latest():
    window = RecentWindow(size=3)
    for message in "abcde":
        window.add(message)
    assert window.items() == ["c", "d", "e"]


def test_linked_list_round_trip_and_reverse():
    assert to_list(from_list([1, 2, 3])) == [1, 2, 3]
    assert to_list(reverse(from_list([1, 2, 3]))) == [3, 2, 1]
    assert reverse(None) is None
    assert to_list(reverse(from_list([1]))) == [1]


def test_middle():
    assert middle(from_list([1, 2, 3, 4, 5])).value == 3
    assert middle(from_list([1, 2, 3, 4])).value == 3   # second of the two middles
    assert middle(None) is None


def test_has_cycle():
    head = from_list([1, 2, 3, 4])
    assert has_cycle(head) is False
    tail = head.next.next.next
    tail.next = head.next          # 4 -> 2: a loop
    assert has_cycle(head) is True
    assert has_cycle(None) is False


def test_merge_sorted_lists():
    merged = merge_sorted_lists(from_list([1, 4, 9]), from_list([2, 3, 10]))
    assert to_list(merged) == [1, 2, 3, 4, 9, 10]
    assert to_list(merge_sorted_lists(None, from_list([1]))) == [1]
    assert merge_sorted_lists(None, None) is None
    assert isinstance(merged, Node)
