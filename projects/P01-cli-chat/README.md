# P01 Streaming CLI chat client

**Track:** 0. **Time:** 4-6 hours. **Prerequisites:** lesson 0.4.

## What you build

A chat program for the terminal. You type, the model's reply streams back as it is generated, and the conversation continues with full history. It runs against the offline mock by default and against a real model when `AICOURSE_LLM=claude` is set.

```
$ uv run python p01_chat.py --system "You are a concise tutor."
Chat started. Type /help for commands.
> My name is Sam.
Nice to meet you, Sam.
> What is my name?
Your name is Sam.
> /usage
2 turns, 61 input tokens, 14 output tokens
> /quit
```

It is small on purpose. The point is to get the fundamentals right: state, streaming, failure handling and testability. Every later project reuses these habits.

## Requirements

1. **Multi-turn chat.** Each turn sends the full history, so follow-up questions work.
2. **Streaming.** Reply text appears as it is generated, not all at once.
3. **System prompt.** Settable with `--system`.
4. **Commands.** `/help`, `/reset`, `/usage`, `/save <file>`, `/load <file>`, `/quit`.
5. **Failure handling.** A failed model call prints a message and does not crash. Afterwards the history is still valid: it alternates user and assistant, with no orphaned user message.
6. **Truncation.** If a reply stops because of the output limit, tell the user.
7. **Offline tests.** The whole program, including the input loop, is tested with `MockLLM`. No test needs a key or a network.

Use the course client (`aicourse.llm`) rather than a provider SDK directly.

## Getting started

Copy [starter/p01_chat_starter.py](starter/p01_chat_starter.py) into your own repository as `p01_chat.py`. It gives you the structure and leaves the behaviour to you.

The one design decision the starter makes for you: `run` takes its `read` and `write` functions as parameters. That is what makes requirement 7 possible. Notice how it separates the part that holds state (`ChatSession`) from the part that touches the terminal (`run`).

Suggested order:

1. `ChatSession.send` without streaming concerns: get two turns working in a test.
2. `run` with plain messages and `/quit`.
3. Commands, one at a time, each with a test.
4. Failure handling. Use `MockLLM(fail_times=1)`.
5. Save and load. Use pytest's `tmp_path`.
6. Try it against a real model.

## Done when

- It holds a multi-turn conversation, in the mock and against a real model.
- Your tests pass with no API key set, and cover every requirement above.
- Your README explains your design and one thing you would improve.

## Rubric

| Area | Meets the bar | Exceeds it |
|---|---|---|
| Correctness | All seven requirements work | Also handles Ctrl-C during a reply, and invalid saved files |
| State handling | History is valid after every success and failure | A test proves it for an abandoned stream as well |
| Tests | Each requirement has a test; none uses the network | The input loop is tested end to end with scripted input |
| Design | State and terminal I/O are separate | No function mixes model calls, parsing and printing |
| README | Explains what it does and how to run it | Explains a trade-off you made and why |

## Stretch goals

- Trim old history when the conversation exceeds a token budget (lesson 0.4, exercise 1), and tell the user when it happens.
- Show the running cost with `/usage`, given prices on the command line.
- Add `/system <text>` to change the system prompt mid-conversation. What should happen to the existing history?

## Reference solution

[solution/p01_chat.py](solution/p01_chat.py), tested by [solution/test_p01_chat.py](solution/test_p01_chat.py). Open it only after yours meets the bar, then compare: where does it roll back history, and how does it test the loop?
