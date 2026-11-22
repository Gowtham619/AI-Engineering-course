import time

from aicourse.tooluse import ToolCall, execute, tool
from support_tools import issue_refund, lookup_order
from support_tools_solutions import audited, dry_run, truncated, with_timeout


@tool
def big(n: int) -> str:
    """Return a long string of n characters.

    Args:
        n: How many characters.
    """
    return "x" * n


def run(t, args):
    return execute(ToolCall("1", t.name, args), {t.name: t})


def test_truncated():
    assert run(truncated(big, 50), {"n": 40})["content"] == "x" * 40
    content = run(truncated(big, 50), {"n": 200})["content"]
    assert content.startswith("x" * 50) and "150 more characters" in content


def test_with_timeout():
    @tool
    def slow(s: float) -> str:
        """Sleep for s seconds, then return.

        Args:
            s: Seconds to wait.
        """
        time.sleep(s)
        return "ok"
    assert run(with_timeout(slow, 0.5), {"s": 0.01})["content"] == "ok"
    result = run(with_timeout(slow, 0.05), {"s": 0.5})
    assert result["is_error"] and "TimeoutError" in result["content"]


def test_audited_records_success_and_failure():
    log = []
    run(audited(big, log), {"n": 3})
    run(audited(lookup_order, log), {"order_id": "A0000"})
    assert [e["ok"] for e in log] == [True, False] and "A0000" in log[1]["error"]
    assert log[0]["input"] == {"n": 3}


def test_dry_run_only_affects_side_effects():
    assert dry_run(big) is big
    assert run(dry_run(issue_refund), {"order_id": "A1", "reason": "late"})["content"].startswith("DRY RUN")
