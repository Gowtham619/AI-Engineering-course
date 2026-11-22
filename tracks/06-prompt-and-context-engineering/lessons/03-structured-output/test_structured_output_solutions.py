import pytest
from pydantic import ValidationError

from structured_output_solutions import CheckedAnswer, LenientTicketAnswer, batch_schema, expected_requests


def test_lenient_normalizes_but_still_rejects_unknown_labels():
    assert LenientTicketAnswer.model_validate({"category": " Billing", "urgency": "LOW", "order_id": None}).category == "billing"
    with pytest.raises(ValidationError):
        LenientTicketAnswer.model_validate({"category": "payments", "urgency": "low", "order_id": None})


def test_cross_field_rule():
    with pytest.raises(ValidationError, match="order number"):
        CheckedAnswer.model_validate({"category": "refund", "urgency": "low", "order_id": None})
    assert CheckedAnswer.model_validate({"category": "refund", "urgency": "low", "order_id": "A1234"})


def test_batch_schema_and_expected_requests():
    assert batch_schema()["properties"]["items"]["type"] == "array"
    assert expected_requests(1.0, 0.0, 3) == (1.0, 1.0)
    requests, success = expected_requests(0.0, 0.95, 3)
    assert requests == pytest.approx(1 + 1 + 0.05) and success == pytest.approx(1 - 0.05 ** 2)
