import pytest
from pydantic import ValidationError

from data_models_solutions import ChatRequest, InMemoryVectorStore, Usage


def test_chat_request_accepts_valid_input_and_applies_defaults():
    request = ChatRequest.model_validate({"messages": [{"role": "user", "content": "hi"}]})
    assert request.max_tokens == 1024
    assert request.messages[0].role == "user"


@pytest.mark.parametrize("payload", [
    {"messages": []},
    {"messages": [{"role": "system", "content": "hi"}]},
    {"messages": [{"role": "assistant", "content": "hi"}]},
    {"messages": [{"role": "user", "content": "   "}]},
    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
])
def test_chat_request_rejects_invalid_input(payload):
    with pytest.raises(ValidationError):
        ChatRequest.model_validate(payload)


def test_vector_store_returns_nearest_by_cosine():
    store = InMemoryVectorStore()
    store.add("east", [1.0, 0.0])
    store.add("north", [0.0, 1.0])
    store.add("northeast", [1.0, 1.0])
    assert store.search([0.9, 0.1], k=2) == ["east", "northeast"]
    assert store.search([0.0, 5.0], k=1) == ["north"]  # length does not matter, direction does


def test_usage_adds_and_totals():
    total = sum([Usage(10, 5), Usage(20, 7)], Usage())
    assert total == Usage(30, 12) and total.total == 42
