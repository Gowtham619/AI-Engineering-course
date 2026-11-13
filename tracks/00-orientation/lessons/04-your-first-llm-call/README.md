# 0.4 Your first LLM call

**Time:** about 2 hours. **Prerequisites:** 0.2.

**After this lesson you can:**

- Call a language model from Python and read everything in the response
- Explain why a model has no memory and how conversations work anyway
- Estimate what a call and a conversation cost
- Stream a response
- Use the course's offline mock so your tests need no API key

## Why it matters

Every system in this course, from RAG to agents to harnesses, is built out of one primitive: send messages to a model, get a message back. Agents are this call in a loop. If you understand exactly what goes in, what comes out, and what it costs, nothing later is magic.

## Concept

### A call is a function from messages to a message

You send a list of messages. The model returns one more.

```python
messages = [
    {"role": "user", "content": "In one sentence, what is a token?"},
]
```

There are two roles in the conversation. `user` is input to the model. `assistant` is what the model said. A separate **system prompt** sets the model's role and rules for the whole conversation ("You are a concise tutor"); it is the application developer's voice, where `user` is the end user's.

### Tokens

Models do not read characters or words. They read **tokens**: chunks of text, typically a short word or part of a longer one. For English, one token is about four characters, or three-quarters of a word. Lesson 5.1 builds a tokenizer; for now, three facts matter:

- You are billed per token, separately for input and output, and output costs several times more.
- The model can only read a limited number of tokens at once: its **context window**.
- `max_tokens` caps the length of the reply. It is a hard cut-off, not a target: the model does not plan around it, and a reply that hits it stops mid-sentence.

### What comes back

| Field | Meaning |
|---|---|
| Content | A list of blocks. Text blocks hold the answer; other block types (reasoning, tool calls) appear in later lessons |
| Stop reason | Why generation ended |
| Usage | Input and output token counts for this call |
| Model | Which model actually answered |

Always check the stop reason before trusting the text.

| Stop reason | Meaning | What to do |
|---|---|---|
| `end_turn` | The model finished | Use the reply |
| `max_tokens` | The reply was cut off | Raise the limit or ask for less |
| `refusal` | The request was declined | Do not treat the text as an answer |
| `tool_use` | The model wants to call a tool | Track 6 onward |

### Models have no memory

This surprises almost everyone. Each call is independent; the model remembers nothing from the previous one. A chat application creates the appearance of memory by sending the **entire conversation** again on every turn:

```
Turn 1 sends:  [user: "My name is Sam."]
Turn 2 sends:  [user: "My name is Sam."]  [assistant: "Hi Sam."]  [user: "What is my name?"]
```

Two consequences follow, and both come up constantly later in the course:

1. **You own the state.** What the model "knows" is exactly what you put in the messages. Deciding what goes in is context engineering (Track 6) and context management (Track 10).
2. **Cost grows with every turn.** Each turn re-sends everything before it.

### Worked example: cost

Prices are quoted per million tokens. Take a model priced at $4 input and $20 output, which is Claude Opus 5.5's list price at the time of writing (check your provider's pricing page for current numbers).

A single call with 1,000 input tokens and 500 output tokens:

```
(1,000 × $4 + 500 × $20) / 1,000,000 = $0.014
```

Now a ten-turn conversation where each user message is 100 tokens and each reply is 200:

| Turn | Input tokens sent | Why |
|---|---|---|
| 1 | 100 | First message |
| 2 | 400 | 100 + 200 of history, plus 100 new |
| 3 | 700 | |
| 10 | 2,800 | |
| **Total** | **14,500** | |

The user typed only 1,000 tokens, but you paid for 14,500 input tokens, because history is re-sent. Input cost grows with the square of the conversation length. Managing this is a real engineering problem; prompt caching (lesson 12.8) and compaction (lesson 10.3) are the main tools.

### Streaming

A long reply can take many seconds. With streaming, the API sends text as it is generated, so the user starts reading almost immediately. The total time is the same; the perceived wait is much shorter. Use streaming for anything a person watches, and for any long output, since a long non-streaming request can hit network timeouts.

### Models are not deterministic

The same prompt can produce different replies on different calls. You cannot test an LLM feature by comparing against one exact expected string. This is why the course treats evaluation as a core skill, and why your unit tests should not call a real model at all.

## Build it from scratch

### The raw call

This is the whole thing, using the official SDK:

```python
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

message = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    system="You are a concise tutor.",
    messages=[{"role": "user", "content": "In one sentence, what is a token?"}],
)

for block in message.content:
    if block.type == "text":
        print(block.text)
print(message.stop_reason, message.usage.input_tokens, message.usage.output_tokens)
```

Note the loop: `content` is a list of blocks, so check each block's type instead of assuming the first one is text.

### The course client

Calling a provider's SDK directly everywhere would tie every lesson to one vendor and make every test need a key. So the course has a small shared client, [src/aicourse/llm.py](../../../../src/aicourse/llm.py), about 170 lines. Read it now; you will use it in every track.

- `LLM` is a protocol with two methods: `complete(messages, system, max_tokens)` returns a `Reply`, and `stream(...)` yields text chunks and then stores the full `Reply` in `last_reply`.
- `Reply` carries `text`, `input_tokens`, `output_tokens`, `stop_reason` and `model`.
- `MockLLM` is an offline stand-in. It echoes the last user message, or plays back replies you script, and records every call so tests can assert on what was sent.
- `ClaudeLLM` is the adapter for the Claude API. It also asks the API to retry on a fallback model if a request is declined.
- `get_llm()` returns the mock unless the `AICOURSE_LLM` environment variable says otherwise.

This is the adapter pattern: your code depends on a small interface you own, and each provider gets one class that implements it. Supporting another provider means writing one more class, not editing every lesson.

### This lesson's code

[first_call.py](first_call.py) has three pieces. `ask` is a single stateless call. `cost_usd` is the formula above. `Conversation` is the "memory" from the concept section:

```python
def send(self, text):
    self.messages.append({"role": "user", "content": text})
    try:
        reply = self.llm.complete(self.messages, system=self.system)
    except Exception:
        self.messages.pop()  # keep the history valid if the call failed
        raise
    self.messages.append({"role": "assistant", "content": reply.text})
    ...
```

Run it offline, then, if you have a key, against a real model:

```bash
uv run python tracks/00-orientation/lessons/04-your-first-llm-call/first_call.py
```

```bash
AICOURSE_LLM=claude uv run python tracks/00-orientation/lessons/04-your-first-llm-call/first_call.py
```

With the real model, the follow-up question "What is my name?" is answered correctly, and only because `Conversation` sent the first exchange again. [test_first_call.py](test_first_call.py) proves that with the mock by inspecting exactly which messages each call received.

## In production

- **Other providers have the same shape.** Every major API takes a model name, a list of role-tagged messages and a token limit, and returns text, a stop reason and usage. Field names differ; the ideas transfer.
- **Retries.** Official SDKs already retry rate limits and server errors with backoff. Add your own retry only for behaviour they lack; exercise 2 has you write one so you understand it.
- **Timeouts and long outputs.** Stream anything long.
- **Model choice.** Start with the most capable model to find out whether the task is possible, then try cheaper ones against your evaluation set. Do not guess.
- **Model settings.** Providers expose controls for reasoning depth and, on some models, sampling randomness. They differ by provider and by model generation, so read the current documentation for the model you use.

## Pitfalls

- **Ignoring the stop reason.** A reply cut off at `max_tokens` looks like an answer and is not one. Detect it; do not parse truncated output.
- **Assuming the model remembers.** If the answer needs earlier information, that information must be in this call's messages.
- **Unbounded history.** A long-running chat eventually exceeds the context window or the budget. Exercise 1 is the simplest fix.
- **Tests that call a real model.** They are slow, cost money, and fail at random. Use the mock for logic; use evaluations (Track 6) for quality.
- **Reading only the first content block.** Responses can contain several blocks of different types.
- **A key in the code.** See lesson 0.2.

## Exercises

See [exercises.md](exercises.md). Solutions are in [first_call_solutions.py](first_call_solutions.py), tested by [test_first_call_solutions.py](test_first_call_solutions.py).

## Quiz

1. What are the two message roles, and what is the system prompt for?
2. A reply has stop reason `max_tokens`. What happened?
3. How does a chat application make a model appear to remember earlier turns?
4. Why does input cost grow faster than the number of turns?
5. Does streaming make the full reply arrive sooner?
6. Why should unit tests not call a real model?

<details>
<summary>Answers</summary>

1. `user` (input) and `assistant` (the model's replies). The system prompt sets the model's role and rules for the whole conversation, on behalf of the application.
2. The reply hit the output limit and was cut off before the model finished.
3. It re-sends the whole conversation history with every call.
4. Every turn re-sends all earlier turns, so total input tokens grow with the square of the conversation length.
5. No. Total time is about the same; the first text arrives much sooner.
6. Real calls are slow, cost money and are non-deterministic, so the tests would be flaky and expensive.

</details>

## Interview questions

1. **Walk me through what happens when a user sends the fifth message in a chat.** The application appends it to the stored history, sends the system prompt plus all nine prior messages plus the new one, receives one assistant message with usage and a stop reason, checks the stop reason, stores the reply. Mention that the model itself is stateless.
2. **How would you estimate the monthly cost of an LLM feature?** Tokens per request (input and output separately) times price, times requests per user, times users; account for history growth, retries and caching; measure real token counts rather than guessing.
3. **A user reports that answers are sometimes cut off. What do you check?** The stop reason, the `max_tokens` setting, whether the prompt invites very long output, and whether the application surfaces truncation instead of hiding it.
4. **How do you test code that calls an LLM?** Separate deterministic logic from model quality. Unit-test logic against a fake that implements the same interface; evaluate quality with a labelled set and metrics; run a small number of live smoke tests outside the unit suite.
5. **Why wrap a provider SDK in your own interface?** Testability, the ability to switch or mix providers, and one place for cross-cutting concerns such as logging, retries and cost tracking. Note the cost: you must keep the interface small or it becomes a leaky abstraction.

## Further reading

- Your provider's Messages API reference and pricing page
- Anthropic SDK for Python, README
