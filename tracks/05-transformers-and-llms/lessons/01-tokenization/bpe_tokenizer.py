"""Lesson 5.1: a byte-pair-encoding tokenizer from scratch.

    uv run python tracks/05-transformers-and-llms/lessons/01-tokenization/bpe_tokenizer.py
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# Split text into chunks before merging: a word with its leading space, a run of
# punctuation with its leading space, or a run of whitespace. Merges never cross
# a chunk boundary, which keeps tokens aligned with words and makes training fast.
CHUNK = re.compile(r" ?\w+| ?[^\w\s]+|\s+")

Pair = tuple[int, int]


def pair_counts(sequences: dict[tuple[int, ...], int]) -> Counter[Pair]:
    """How often each adjacent pair of tokens occurs, weighted by how often its chunk occurs."""
    counts: Counter[Pair] = Counter()
    for sequence, frequency in sequences.items():
        for pair in zip(sequence, sequence[1:]):
            counts[pair] += frequency
    return counts


def merge(sequence: tuple[int, ...], pair: Pair, new_id: int) -> tuple[int, ...]:
    """Replace every occurrence of `pair` in the sequence with `new_id`."""
    out, i = [], 0
    while i < len(sequence):
        if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(sequence[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Byte-level BPE, the scheme used by GPT-style models.

    The starting vocabulary is the 256 possible bytes, so any text at all can
    be encoded. Training repeatedly finds the most frequent adjacent pair of
    tokens and gives it a new token ID of its own.
    """

    def __init__(self) -> None:
        self.merges: dict[Pair, int] = {}                                # pair -> new token ID, in training order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    def train(self, text: str, vocab_size: int) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256, the number of bytes")
        # Count each distinct chunk once; real text repeats the same words constantly.
        sequences = {tuple(chunk.encode("utf-8")): count
                     for chunk, count in Counter(CHUNK.findall(text)).items()}
        for new_id in range(256, vocab_size):
            counts = pair_counts(sequences)
            if not counts:
                break                                                   # nothing left to merge
            # The most frequent pair; ties go to the smaller pair, so training is deterministic.
            pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            merged: dict[tuple[int, ...], int] = {}
            for sequence, frequency in sequences.items():
                new_sequence = merge(sequence, pair, new_id)
                merged[new_sequence] = merged.get(new_sequence, 0) + frequency
            sequences = merged
        self._cache.clear()

    def add_special_token(self, token: str) -> int:
        """A token such as <|endoftext|> that is never split and never produced by merging."""
        new_id = len(self.vocab)
        self.special[token] = new_id
        self.vocab[new_id] = token.encode("utf-8")
        return new_id

    def _encode_chunk(self, chunk: str) -> list[int]:
        if chunk not in self._cache:
            ids = tuple(chunk.encode("utf-8"))
            while len(ids) > 1:
                # Apply the earliest-learned merge that is present, as in training.
                candidates = [p for p in zip(ids, ids[1:]) if p in self.merges]
                if not candidates:
                    break
                pair = min(candidates, key=lambda p: self.merges[p])
                ids = merge(ids, pair, self.merges[pair])
            self._cache[chunk] = list(ids)
        return self._cache[chunk]

    def encode(self, text: str) -> list[int]:
        if self.special:
            pattern = "(" + "|".join(re.escape(t) for t in self.special) + ")"
            parts = re.split(pattern, text)
        else:
            parts = [text]
        ids: list[int] = []
        for part in parts:
            if part in self.special:
                ids.append(self.special[part])
            else:
                for chunk in CHUNK.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids: list[int]) -> str:
        # A token can end in the middle of a multi-byte character, so join the
        # bytes first and decode once; never decode token by token.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_strings(self, text: str) -> list[str]:
        """The text of each token, for looking at how a string was split."""
        return [self.vocab[i].decode("utf-8", errors="replace") for i in self.encode(text)]

    def __len__(self) -> int:
        return len(self.vocab)

    def save(self, path: Path) -> None:
        data = {"merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
                "special": self.special}
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        data = json.loads(Path(path).read_text())
        tokenizer = cls()
        for a, b, new_id in data["merges"]:
            tokenizer.merges[(a, b)] = new_id
            tokenizer.vocab[new_id] = tokenizer.vocab[a] + tokenizer.vocab[b]
        for token, token_id in data["special"].items():
            tokenizer.special[token] = token_id
            tokenizer.vocab[token_id] = token.encode("utf-8")
        return tokenizer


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
