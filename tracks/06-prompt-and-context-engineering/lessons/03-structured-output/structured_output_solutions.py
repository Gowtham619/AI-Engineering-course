"""Solutions for lesson 6.3.

    uv run python tracks/06-prompt-and-context-engineering/lessons/03-structured-output/structured_output_solutions.py
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from structured_output import Category, TicketAnswer, api_schema


# 1. Tolerant input: fix what is harmless, reject what is not ---------------------------------------------------------

class LenientTicketAnswer(TicketAnswer):
    """Lower-cases and trims labels before checking them. 'Billing ' becomes 'billing'; 'payments' is still rejected."""

    @field_validator("category", "urgency", mode="before")
    @classmethod
    def normalize(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


# 2. Rules a schema cannot express -----------------------------------------------------------------------------------

class CheckedAnswer(TicketAnswer):
    """A cross-field rule: a refund needs an order number to act on."""

    @model_validator(mode="after")
    def refund_needs_order(self):
        if self.category == "refund" and self.order_id is None:
            raise ValueError("a refund ticket must include the order number; ask the customer for it")
        return self


# 3. Many items in one reply -------------------------------------------------------------------------------------------

class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[TicketAnswer]


def batch_schema() -> dict:
    schema = Extraction.model_json_schema()
    schema["additionalProperties"] = False
    return schema


# 4. What repair costs ---------------------------------------------------------------------------------------------------

def expected_requests(p_first: float, p_repair: float, max_attempts: int) -> tuple[float, float]:
    """(expected requests per item, probability of ending with a valid answer) when the first attempt
    succeeds with probability p_first and each repair with p_repair."""
    expected, p_still_failing = 0.0, 1.0
    for attempt in range(max_attempts):
        expected += p_still_failing
        p_still_failing *= 1 - (p_first if attempt == 0 else p_repair)
    return expected, 1 - p_still_failing


if __name__ == "__main__":
    print(LenientTicketAnswer.model_validate_json('{"category": " Billing", "urgency": "LOW", "order_id": null}'))
    try:
        CheckedAnswer.model_validate_json('{"category": "refund", "urgency": "low", "order_id": null}')
    except ValidationError as e:
        print(f"rejected: {e.errors()[0]['msg']}")
    print(f"batch schema items refer to: {batch_schema()['properties']['items']['items']}")
    for p_first in (0.0, 0.5, 0.95):
        requests, success = expected_requests(p_first, 0.95, 3)
        print(f"first attempt valid {p_first:.0%}: {requests:.2f} requests per item, {success:.2%} end valid")
    print(sorted(api_schema()["properties"]), Category.__args__)
