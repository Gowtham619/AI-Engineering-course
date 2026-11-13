# 1.3 Classes, dataclasses and protocols

**Time:** about 3 hours. **Prerequisites:** 1.1, 1.2.

**After this lesson you can:**

- Choose between a plain class, a dataclass and a Pydantic model
- Define an interface with a Protocol and say how it differs from an abstract base class
- Validate untrusted JSON, such as model output, with Pydantic
- Write code against an interface so it can be tested with a fake

## Why it matters

Two things in this lesson show up in nearly every AI codebase. Pydantic is how you turn a model's JSON output into data you can trust, and how agent frameworks generate tool schemas. Protocols are how you make the model, the retriever and the vector store swappable, which is what lets you test without a network. The `LLM` type you used in lesson 0.4 is a Protocol.

## Concept

### Three ways to hold data

| | Plain class | `@dataclass` | Pydantic `BaseModel` |
|---|---|---|---|
| Boilerplate | You write `__init__`, `__repr__`, `__eq__` | Generated | Generated |
| Checks types at runtime | No | No | Yes, and converts where safe |
| Parses JSON | No | No | Yes |
| Produces a JSON Schema | No | No | Yes |
| Cost | None | None | A dependency; validation time |
| Use for | Objects with behaviour | Internal data you construct yourself | Data crossing a boundary: API input, model output, config files |

The rule: validate at the edges with Pydantic, use dataclasses inside.

### Dataclasses

```python
@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, str] = field(default_factory=dict)
```

- `frozen=True` makes instances immutable. Prefer it: immutable data cannot be changed behind your back.
- `field(default_factory=dict)` creates a new dict per instance. Writing `metadata: dict = {}` is rejected by dataclasses precisely because it would be shared; this is the mutable-default pitfall from lesson 1.1.
- `__post_init__` runs after the generated `__init__`, for validation.
- `order=True` generates comparisons. With `field(compare=False)` on some fields, you choose what sorting uses.

Type annotations on a dataclass are not enforced: `Document(1, 2)` is accepted.

### Abstract base classes and protocols

Both describe "anything with these methods". They differ in how a class opts in.

| | Abstract base class (ABC) | Protocol |
|---|---|---|
| A class conforms by | Inheriting from it | Having the right methods |
| Can share implementation | Yes | No |
| Checked | At instantiation: missing methods raise `TypeError` | By a static type checker |
| Use when | You own the hierarchy and want shared code | You want to accept anything with the right shape, including classes you do not own and test fakes |

```python
class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredDocument]: ...
```

Any class with a matching `retrieve` method is a `Retriever`. This is structural typing, the formal version of duck typing.

The design point: write functions against the interface, not a concrete class.

```python
def answer_context(retriever: Retriever, query: str) -> str: ...
```

Now a BM25 retriever, a vector retriever and a three-line test fake all work, and `answer_context` never changes. This is dependency inversion, and it is the main reason well-built AI systems are testable.

### Pydantic

A model declares fields with types and constraints. Constructing one from untrusted data either gives you a valid object or raises an error listing everything that is wrong.

```python
class Invoice(BaseModel):
    vendor: str
    currency: Literal["USD", "EUR", "INR"]
    total: float = Field(gt=0)
    line_items: list[LineItem] = Field(min_length=1)

invoice = Invoice.model_validate_json(text_from_model)
```

- `Literal[...]` restricts a field to listed values.
- `Field(gt=0)`, `Field(min_length=1)` add constraints.
- `@field_validator` checks or cleans one field; `@model_validator(mode="after")` checks rules across fields.
- `Invoice.model_json_schema()` returns a JSON Schema. Model APIs accept such schemas to constrain output and to describe tools (Track 6).

## Build it from scratch

[data_models.py](data_models.py) has all four ideas; [test_data_models.py](test_data_models.py) tests them.

`KeywordRetriever` does not inherit from `Retriever`, and the test asserts that. It still passes `isinstance(retriever, Retriever)` because the protocol is marked `@runtime_checkable`, and `answer_context` accepts both it and a fake defined inside a test.

`Invoice` shows the pattern you will use for every structured output in the course. A model asked to extract an invoice might return a currency you do not support, a total that disagrees with the items, or broken JSON. `parse_invoice` turns all of those into one `ValueError` with readable reasons:

```python
try:
    return Invoice.model_validate_json(json_text)
except ValidationError as e:
    reasons = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                        for err in e.errors())
    raise ValueError(reasons) from e
```

Those reasons are useful twice: for your logs, and to send back to the model so it can correct its output (lesson 6.3).

## In production

- Pydantic is the validation layer of FastAPI, of most agent frameworks, and of the structured-output helpers in model SDKs.
- `pydantic-settings` loads typed configuration from environment variables.
- For very hot paths, dataclasses or `msgspec` avoid validation cost. Measure before switching.
- Use `@runtime_checkable` sparingly: `isinstance` against a protocol checks only that the methods exist, not their signatures.

## Pitfalls

- **Assuming dataclass annotations are checked.** They are documentation plus input for type checkers. Use Pydantic when the data is untrusted.
- **Trusting model output because it parsed.** Valid JSON with the wrong meaning is common. Validate values and cross-field rules, as `total_matches_items` does.
- **Deep inheritance hierarchies.** Prefer small protocols and composition. If you are three levels deep, something is wrong.
- **Mutating a "frozen" dataclass's contents.** `frozen` stops reassigning fields; it does not freeze a dict or list held in one.
- **Pydantic v1 examples.** Much older material uses `.dict()`, `.parse_raw()` and `@validator`. Version 2 uses `.model_dump()`, `.model_validate_json()` and `@field_validator`.

## Exercises

See [exercises.md](exercises.md). Solutions: [data_models_solutions.py](data_models_solutions.py).

## Quiz

1. Does `@dataclass` check field types at runtime?
2. Why `field(default_factory=list)` instead of `= []`?
3. How does a class conform to a Protocol?
4. When would you choose an ABC over a Protocol?
5. Which validator type checks a rule involving two fields?

<details>
<summary>Answers</summary>

1. No. Annotations are not enforced.
2. So each instance gets its own list instead of sharing one.
3. By having methods with matching names and signatures; no inheritance is needed.
4. When subclasses should inherit shared implementation and you control the hierarchy.
5. A `@model_validator`, typically with `mode="after"`.

</details>

## Interview questions

1. **Dataclass or Pydantic model?** Dataclass for internal, trusted data; Pydantic at boundaries where data must be parsed and validated. Mention runtime cost and schema generation.
2. **How do you get reliable structured output from an LLM?** Define a schema, constrain or instruct the model with it, validate the result, and on failure retry with the validation errors; validate semantics, not just syntax.
3. **What is structural typing, and why is it useful for testing?** Conformance by shape; lets you pass a simple fake wherever an interface is expected, without inheritance or patching.
4. **Explain dependency inversion with an example.** High-level code depends on an interface (`Retriever`), and concrete implementations are passed in; swapping BM25 for vector search requires no change to the caller.
