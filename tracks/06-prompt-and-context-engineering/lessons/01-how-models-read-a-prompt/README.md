# 6.1 How models read a prompt

**Time:** about 2 hours. **Prerequisites:** 0.4, 5.1, 5.3. **Needs:** nothing beyond the base install.

**After this lesson you can:**

- Say exactly what a model receives when you send a system prompt and messages
- Validate a request before sending it
- Budget a context window, including room for the reply
- Keep a long conversation within its window, and predict what it costs

## Why it matters

Every technique in this track works on one object: the sequence of tokens the model reads. The API shows you a tidy structure with a system field and a list of messages, but the model never sees that structure. It sees one long string of tokens with markers between the parts, and it continues that string.

Knowing this explains much behaviour that otherwise looks arbitrary: why the system prompt carries weight, why a model forgets the start of a long chat, why a conversation gets more expensive with every turn, and why text pasted in by a user must never be able to pose as an instruction from you.

## Concept

### Roles

A request has three kinds of text:

| Part | Who writes it | Typical content |
|---|---|---|
| **System prompt** | You, the developer | Who the model is, the task, rules, output format, tools |
| **User messages** | The person using your product, or your code | Questions, documents, data |
| **Assistant messages** | The model, in earlier turns | Its previous replies |

Models are trained to give the system prompt more authority than user messages, and to treat their own earlier replies as things they said. That ranking is a learned habit, not a hard guarantee (lesson 6.8).

### One sequence of tokens

A **chat template** joins the parts into one string with special marker tokens between turns, then ends with the header of the next assistant turn:

```
<|start|>system
You are a support assistant. Answer in one sentence.<|end|>
<|start|>user
Where is my package?<|end|>
<|start|>assistant
It left the warehouse yesterday.<|end|>
<|start|>user
When will it arrive?<|end|>
<|start|>assistant
```

That last line is the **generation prompt**. The model continues from it, which is how it knows it is its turn to speak and in which role. When it produces the end marker, generation stops.

Each model family has its own template. With a hosted API you never see it; with an open model you must use the right one (lesson 5.1), because a different layout produces worse output and no error.

### The markers must be safe

The markers are special tokens (lesson 5.1). If a user could type `<|end|>` and have it encoded as the real marker, they could close their own turn and write a fake system turn. Hosted APIs prevent this. If you build prompts for open models yourself, encode all content with special tokens disabled.

### Statelessness

The Messages API keeps no memory between requests. To continue a conversation you send the whole history again. Consequences:

- **The model knows only what is in this request.** Anything you drop from the history is gone.
- **Cost grows with every turn.** Turn 50 re-sends turns 1 to 49. Total input tokens grow with the *square* of the number of turns.
- **You can edit history.** Trimming, summarizing and rewriting earlier turns are all just changes to the list you send.

### The context window

The **context window** is the most tokens a model can handle in one request: the input *plus* the output it generates. Two rules:

1. Reserve room for the reply. If the input fills the window, there is no space to answer.
2. Being able to fit does not mean being able to use. Models attend less reliably to material in the middle of very long inputs than to material at the start and end (often called "lost in the middle"), and quality on long inputs varies by model. Put what matters where it is easy to find, and do not send what is not needed (lesson 6.5).

### Position

Two practical consequences of how models read:

- **Long documents first, instructions and question last.** With a long document in the prompt, an instruction placed after it, close to where the model starts writing, is followed more reliably than one placed before it.
- **The system prompt for what holds across the conversation**, the latest user turn for what this turn needs.

## Build it from scratch

[prompt_anatomy.py](prompt_anatomy.py) has four parts.

```bash
uv run python tracks/06-prompt-and-context-engineering/lessons/01-how-models-read-a-prompt/prompt_anatomy.py
```

### The template and safe encoding

`render` produces the layout above. `encode_chat` turns it into token IDs with the course tokenizer, encoding markers as special tokens and content with `allow_special=False`:

```python
ids += tokenizer.encode(START) + tokenizer.encode(f"{role}\n", allow_special=False)
ids += tokenizer.encode(content, allow_special=False) + tokenizer.encode(END) + tokenizer.encode("\n")
```

```
125 tokens, 5 turns (system, 3 messages, and the assistant's turn to come)
a user message containing fake markers: 3 turns, not 4 (the markers were encoded as ordinary text)
```

(The `allow_special` option was added to the shared tokenizer for this lesson.)

### Validating a request

`validate` catches what an API rejects and what is usually a bug: a conversation that starts with the assistant, a `system` role inside the message list (it belongs in the system field), empty content, and ending on an assistant turn so that there is nothing to answer.

### Budgets and cost

```
150,000 input + 64,000 output tokens in a 200,000 window fits? False
  10-turn chat:     39,000 input tokens billed in total,   3,000 output
  50-turn chat:    595,000 input tokens billed in total,  15,000 output
 100-turn chat:  2,190,000 input tokens billed in total,  30,000 output
```

A chat with a 2,000-token system prompt, 100-token questions and 300-token replies. Ten times the turns costs 56 times the input tokens. The solutions turn this into money: at $4 and $20 per million tokens the 100-turn chat costs $9.36, and $2.26 if 90% of each request's input is served from the prompt cache (lesson 6.5). Caching repeated history is the first thing to set up for any multi-turn product.

### Trimming history

`trim_history` drops the oldest turns until the conversation fits, with four rules: keep the latest message, optionally keep the first user message (it often states the task), drop user-assistant pairs together so roles keep alternating, and mark the gap.

```
trimmed a 21-message chat to 9 messages: ['0', '…', '14', '15', '16', '17', '18', '19', '20']
```

### Where the instruction goes

The same JSON-format instruction, placed before or after a 150-word background document, for 200 tickets:

```
format compliance by instruction position (simulated model): {'instruction first': 0.74, 'instruction last': 1.0}
```

**These numbers come from a simulator, not a real model.** Track 6 uses `aicourse.simllm.SimLLM` for experiments whose point is how wording changes behaviour, because they must run offline and free. SimLLM is a set of explicit rules, each copying a behaviour reported for real models; its source lists every rule and probability. The 74% is rule 9 of the simulator, not a measurement of any model. What carries over is the method: hold everything fixed, change one thing, measure on many inputs. Set `AICOURSE_LLM=claude` to run the same code against a real model; it costs money, so check the price first.

A note on what is not here. This lesson was meant to measure position effects on the course's own small transformer, trained to recall a value from a list of key-value pairs. After 10,000 training steps it was still at 27%, roughly the accuracy of guessing among the values present: it never learned the lookup. Small models trained briefly often fail on exactly this kind of task, which needs a specific attention circuit to form. Rather than present an effect the experiment did not show, the lesson leaves it out.

## In production

- **Count tokens with the provider's endpoint** (Anthropic's `count_tokens`) before a request you are unsure fits.
- **Set `max_tokens` deliberately.** It caps the reply and must fit in the window with the input.
- **Cache the stable prefix** of multi-turn conversations: the system prompt, tool definitions and older history (lesson 6.5).
- **Trim or summarize long conversations** before the window fills, not after the request fails. Some providers offer server-side compaction that summarizes automatically.
- **Mid-conversation instructions.** Some current models accept a `system` role message partway through the messages list for operator instructions, without invalidating the cache. Check the documentation for your model; on others it is an error.
- **Never put user input in the system prompt.** Build the system prompt from your own text only.
- **Log the exact request** you sent, not only the user's question. Debugging starts there.

## Pitfalls

- **Assuming the model remembers** earlier requests. It sees only what you send.
- **Filling the window** and leaving no room for the reply.
- **Trimming carelessly**: dropping the message that stated the task, or leaving an assistant turn first.
- **Instructions buried before long documents.**
- **The wrong chat template** with an open model.
- **Letting user text create special tokens.**
- **Ignoring quadratic cost** in long conversations and agent loops.

## Exercises

See [exercises.md](exercises.md). Solutions: [prompt_anatomy_solutions.py](prompt_anatomy_solutions.py).

## Quiz

1. What does the model actually receive when you send a system prompt and three messages?
2. What is the generation prompt for?
3. Why must message content be encoded with special tokens disabled?
4. A conversation has twice as many turns. Roughly how do its total input tokens change?
5. Your input is 150,000 tokens in a 200,000-token window. What is the largest safe `max_tokens`?
6. Where should the question go when the prompt includes a long document?

<details>
<summary>Answers</summary>

1. One sequence of tokens: each turn wrapped in role markers, followed by the header of the assistant's next turn.
2. It tells the model that the assistant speaks next, so it continues as the assistant.
3. Otherwise a user could type marker text and forge the end of their turn and a fake system turn.
4. About four times as many: each turn re-sends everything before it.
5. 50,000.
6. After the document, at the end of the prompt.

</details>

## Interview questions

1. **What is the difference between the system prompt and a user message?** The system prompt is the developer's channel for persistent instructions and is given more authority by training; user messages carry the user's input. Both become one token sequence.
2. **Why does a long chat get slower and more expensive?** The API is stateless; every turn re-sends the full history, so input tokens and prefill time grow with each turn. Prompt caching, trimming and summarization address it.
3. **How would you keep a long conversation within the context window?** Reserve output room, trim oldest turns while keeping the task statement and latest message, summarize dropped turns, and use server-side compaction where available.
4. **Where do you put a long document and the question about it?** Document first, question and instructions after it.
5. **Why is it a security issue if users can type special tokens?** They could forge turn boundaries and inject text that the model treats as system or assistant turns.
6. **A model ignores an instruction in a long prompt. What do you check?** Its position relative to long content, conflicting instructions elsewhere, whether it is in the system prompt or buried in user content, and whether the prompt exceeds what the model handles reliably.
