"""Solutions for lesson 6.4.

    uv run python tracks/06-prompt-and-context-engineering/lessons/04-tool-use/support_tools_solutions.py
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace

from aicourse.tooluse import Tool, ToolCall, execute, tool


# 1. Keep results small ----------------------------------------------------------------------------------------------

def truncated(t: Tool, max_chars: int = 2000) -> Tool:
    """Cap a tool's output. Large results fill the context window and bury the important part (lesson 6.5);
    say that the result was cut, so the model can ask for less."""
    def run(**kwargs):
        value = t.function(**kwargs)
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + f"\n[truncated: {len(text) - max_chars} more characters; narrow the request]"
    return replace(t, function=run)


# 2. Never wait forever ------------------------------------------------------------------------------------------------

_POOL = ThreadPoolExecutor(max_workers=4)


def with_timeout(t: Tool, seconds: float) -> Tool:
    def run(**kwargs):
        future = _POOL.submit(t.function, **kwargs)
        try:
            return future.result(timeout=seconds)
        except FutureTimeout:
            raise TimeoutError(f"{t.name} took longer than {seconds} s; try again later or tell the user") from None
    return replace(t, function=run)


# 3. Record every call -------------------------------------------------------------------------------------------------

def audited(t: Tool, log: list[dict]) -> Tool:
    """An audit trail of what the model did, with what arguments, and how it ended. Required for any tool that
    changes something, and the first thing you need when debugging an agent."""
    def run(**kwargs):
        entry = {"tool": t.name, "input": kwargs, "time": time.time()}
        try:
            value = t.function(**kwargs)
            entry["ok"] = True
            return value
        except Exception as e:
            entry["ok"], entry["error"] = False, str(e)
            raise
        finally:
            log.append(entry)
    return replace(t, function=run)


# 4. Describe the action instead of taking it ------------------------------------------------------------------------------

def dry_run(t: Tool) -> Tool:
    """For tools with side effects: report what would happen. Useful for previews, tests and approval screens."""
    if not t.side_effects:
        return t
    return replace(t, function=lambda **kwargs: f"DRY RUN: would call {t.name} with {json.dumps(kwargs)}")


if __name__ == "__main__":
    @tool
    def list_logs(service: str) -> str:
        """Return the recent log lines for a service.

        Args:
            service: The service name.
        """
        return "\n".join(f"{service} line {i}: all good" for i in range(500))

    @tool
    def slow_report(name: str) -> str:
        """Build a report; slow.

        Args:
            name: The report name.
        """
        time.sleep(1.0)
        return "done"

    print(execute(ToolCall("1", "list_logs", {"service": "api"}), {"list_logs": truncated(list_logs, 120)})["content"])
    print(execute(ToolCall("2", "slow_report", {"name": "q3"}), {"slow_report": with_timeout(slow_report, 0.2)}))
    log: list[dict] = []
    execute(ToolCall("3", "list_logs", {"service": "db"}), {"list_logs": audited(list_logs, log)})
    print({k: v for k, v in log[0].items() if k != "time"})

    from support_tools import issue_refund
    print(execute(ToolCall("4", "issue_refund", {"order_id": "A1234", "reason": "late"}),
                  {"issue_refund": dry_run(issue_refund)})["content"])
