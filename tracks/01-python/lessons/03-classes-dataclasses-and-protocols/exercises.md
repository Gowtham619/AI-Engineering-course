# Exercises: 1.3 Classes, dataclasses and protocols

Solutions are in [data_models_solutions.py](data_models_solutions.py).

## 1. Validate a chat request

Write Pydantic models `ChatMessage` and `ChatRequest` for the body of a chat API:

- A message has a `role` of `"user"` or `"assistant"` and non-blank `content`.
- A request has at least one message, the first of which is from the user, and `max_tokens` between 1 and 128,000, defaulting to 1024.

Write tests for one valid payload and at least four different invalid ones. Then print `ChatRequest.model_json_schema()` and read it.

## 2. A vector store behind a protocol

Define a `VectorStore` protocol with `add(id, vector)` and `search(vector, k)`, where `search` returns the IDs of the `k` most similar vectors by cosine similarity. Implement `InMemoryVectorStore` without inheriting from the protocol. Use only the standard library.

Check: is `[0, 5]` closer to `[0, 1]` or to `[1, 1]`? Cosine similarity ignores length. Lesson 3.1 explains why that is usually what you want.

## 3. Token usage as a value object

Write a frozen dataclass `Usage(input_tokens, output_tokens)` that supports `+` and has a `total` property, so that `sum(usages, Usage())` works. Why does `sum` need the second argument?

<details>
<summary>Answer</summary>

`sum` starts from `0` by default and computes `0 + usages[0]`, which fails because `int` does not know how to add a `Usage`. Passing `Usage()` as the start value avoids that. (Implementing `__radd__` to accept `0` is the alternative.)

</details>

## 4. Refactor to a protocol

`answer_context` in the lesson accepts any `Retriever`. Write a second retriever, `LengthRetriever`, that ignores the query and returns the `k` longest documents, and confirm `answer_context` works with it unchanged. Then explain in two sentences what you would have had to change if `answer_context` had been written against `KeywordRetriever` directly.

## 5. Stretch: a retry loop for bad output

Write `extract_invoice(llm, text, attempts=3)` using `aicourse.llm`. It asks the model for invoice JSON, calls `parse_invoice`, and on a `ValueError` sends the error message back to the model and tries again. Test it with `MockLLM(responses=[bad_json, good_json])` and assert that the second call's messages contain the validation error.
