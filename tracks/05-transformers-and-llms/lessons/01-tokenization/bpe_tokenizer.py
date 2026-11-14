"""Lesson 5.1: a byte-pair-encoding tokenizer from scratch.

    uv run python tracks/05-transformers-and-llms/lessons/01-tokenization/bpe_tokenizer.py

The implementation is in src/aicourse/bpe.py, because later lessons reuse it.
This file re-exports it and runs the demonstration.
"""
from __future__ import annotations

from aicourse.bpe import CHUNK, BPETokenizer, merge, pair_counts

__all__ = ["CHUNK", "BPETokenizer", "merge", "pair_counts"]

if __name__ == "__main__":
    from aicourse.tinytext import generate_stories

    text = generate_stories(2_000)
    for vocab_size in (256, 300, 400, 512):
        tokenizer = BPETokenizer()
        tokenizer.train(text, vocab_size)
        tokens = tokenizer.encode(text)
        print(f"vocabulary {vocab_size:>4}: {len(tokens):>7,} tokens, "
              f"{len(text) / len(tokens):.2f} characters per token")

    sentence = "mia the rabbit found a shiny shell."
    print("\n" + sentence)
    print(tokenizer.token_strings(sentence))
    print("\nunseen words:", tokenizer.token_strings("the astronaut photographed a volcano"))
    print("other scripts: ", tokenizer.encode("héllo 🙂"), "->", repr(tokenizer.decode(tokenizer.encode("héllo 🙂"))))
