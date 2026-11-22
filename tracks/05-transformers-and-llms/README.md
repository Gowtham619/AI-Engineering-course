# Track 5: Transformers and LLMs

**Outcome:** You have built and trained a GPT, fine-tuned a small model, and can explain how foundation models are made.

**Prerequisites:** Track 4.

## Lessons

| # | Lesson | What you learn | Status |
|---|---|---|---|
| 5.1 | [Tokenization](lessons/01-tokenization/README.md) | BPE from scratch, WordPiece, SentencePiece, why token counts matter. | Written |
| 5.2 | [The transformer block](lessons/02-the-transformer-block/README.md) | Positional encodings, attention, MLP, layer norm, residual stream. | Written |
| 5.3 | [GPT from scratch](lessons/03-gpt-from-scratch/README.md) | A decoder-only model trained on a small corpus. | Written |
| 5.4 | [Encoders, decoders and model families](lessons/04-encoders-decoders-and-model-families/README.md) | BERT vs GPT vs T5, and what each is used for. | Written |
| 5.5 | [Pretraining and foundation models](lessons/05-pretraining-and-foundation-models/README.md) | Data, objectives, scaling laws, what makes a model a foundation model. | Written |
| 5.6 | [Decoding and sampling](lessons/06-decoding-and-sampling/README.md) | Greedy, beam, temperature, nucleus sampling, constrained decoding. | Written |
| 5.7 | [Small language models](lessons/07-small-language-models/README.md) | SLM architectures, when a 1-4B model beats a frontier model, edge deployment. | Written |
| 5.8 | [Fine-tuning](lessons/08-fine-tuning/README.md) | Full fine-tuning vs LoRA and QLoRA, building an instruction dataset. | Written |
| 5.9 | [Distillation and synthetic data](lessons/09-distillation-and-synthetic-data/README.md) | Teaching a small model with a large one. | Written |
| 5.10 | [RLHF and preference tuning](lessons/10-rlhf-and-preference-tuning/README.md) | Reward models, PPO, DPO, and how chat models learn to be helpful. | Written |
| 5.11 | [Reasoning and multimodal models](lessons/11-reasoning-and-multimodal-models/README.md) | Extended thinking, vision inputs, how they change application design. | Written |
| 5.12 | [LLM evaluation](lessons/12-llm-evaluation/README.md) | Benchmarks, their failure modes, building task-specific evals. | Written |

## Projects

- **P07** [Tokenizer and GPT from scratch](../../projects/P07-tokenizer-and-gpt-from-scratch/README.md)
- **P08** [LoRA fine-tuned small model](../../projects/P08-lora-fine-tuned-small-model/README.md)
