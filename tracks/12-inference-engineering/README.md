# Track 12: Inference Engineering

**Outcome:** You can serve an open model yourself and reason about its latency, throughput and cost.

**Prerequisites:** Track 5.

## Lessons

| # | Lesson | What you learn | Status |
|---|---|---|---|
| 12.1 | Anatomy of an inference request | Tokenize, prefill, decode; time to first token vs tokens per second. | Planned |
| 12.2 | The KV cache | Why generation is fast after the first token, implemented from scratch. | Planned |
| 12.3 | Quantization | Precision formats, GGUF, AWQ, GPTQ, accuracy trade-offs. | Planned |
| 12.4 | Local inference | llama.cpp and Ollama on a laptop. | Planned |
| 12.5 | Serving with vLLM | Continuous batching, paged attention, OpenAI-compatible endpoints. | Planned |
| 12.6 | GPUs and memory | VRAM maths, picking hardware, multi-GPU basics. | Planned |
| 12.7 | Throughput and latency tuning | Batching, concurrency, streaming, load testing. | Planned |
| 12.8 | Cost engineering | Prompt caching, batch APIs, model routing, self-host vs API break-even. | Planned |
| 12.9 | Structured and speculative decoding | Grammar-constrained output and speed-up techniques. | Planned |

## Projects

- **P18** Self-hosted inference service — see [PROJECTS.md](../../PROJECTS.md)
