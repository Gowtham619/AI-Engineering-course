"""Solutions to the coding exercises for lesson 5.1."""
from __future__ import annotations

from bpe_tokenizer import BPETokenizer


class CharTokenizer:
    """Exercise 1: one token per distinct character seen in training."""

    def __init__(self, text: str) -> None:
        self.characters = sorted(set(text))
        self.index = {c: i for i, c in enumerate(self.characters)}

    def encode(self, text: str) -> list[int]:
        return [self.index[c] for c in text]          # raises KeyError on an unseen character

    def decode(self, ids: list[int]) -> str:
        return "".join(self.characters[i] for i in ids)

    def __len__(self) -> int:
        return len(self.characters)


def compression(tokenizer: BPETokenizer, text: str) -> dict[str, float]:
    """Exercise 2: how compactly a tokenizer represents a text."""
    n_tokens = len(tokenizer.encode(text))
    return {"characters_per_token": len(text) / n_tokens,
            "tokens_per_word": n_tokens / max(1, len(text.split()))}


def cost_usd(tokenizer: BPETokenizer, text: str, price_per_million: float) -> float:
    """Exercise 3: what sending a text would cost at a per-million-token price."""
    return len(tokenizer.encode(text)) * price_per_million / 1_000_000


def truncate_to_tokens(tokenizer: BPETokenizer, text: str, max_tokens: int) -> str:
    """Exercise 4: the longest prefix of the text that fits in max_tokens.

    Cut the token list, not the string: cutting characters gives no control
    over the token count.
    """
    return tokenizer.decode(tokenizer.encode(text)[:max_tokens])


def longest_tokens(tokenizer: BPETokenizer, k: int) -> list[str]:
    """Exercise 5: the k longest learned tokens, which shows what the tokenizer found common."""
    learned = [tokenizer.vocab[i].decode("utf-8", errors="replace") for i in range(256, len(tokenizer))]
    return sorted(learned, key=lambda piece: (-len(piece), piece))[:k]
