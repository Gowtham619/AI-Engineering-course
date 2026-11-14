import pytest

from aicourse.tinytext import generate_stories
from bpe_tokenizer import BPETokenizer
from bpe_tokenizer_solutions import (CharTokenizer, compression, cost_usd, longest_tokens,
                                     truncate_to_tokens)


@pytest.fixture(scope="module")
def setup():
    text = generate_stories(500)
    tokenizer = BPETokenizer()
    tokenizer.train(text, 512)
    return tokenizer, text


def test_char_tokenizer(setup):
    _, text = setup
    tokenizer = CharTokenizer(text)
    assert len(tokenizer) == 28                                   # 25 letters (no j), space, full stop, newline
    assert tokenizer.decode(tokenizer.encode("mia found a ball.")) == "mia found a ball."
    with pytest.raises(KeyError):
        tokenizer.encode("Mia")                                   # a capital letter was never seen


def test_compression(setup):
    tokenizer, text = setup
    stats = compression(tokenizer, text)
    assert stats["characters_per_token"] > 3.5
    assert 1.0 <= stats["tokens_per_word"] < 1.6                  # most words are one token here
    assert compression(BPETokenizer(), text)["characters_per_token"] == 1.0


def test_cost(setup):
    tokenizer, _ = setup
    text = " the" * 1000
    assert cost_usd(tokenizer, text, price_per_million=4.0) == pytest.approx(0.004)


def test_truncate_to_tokens(setup):
    tokenizer, text = setup
    cut = truncate_to_tokens(tokenizer, text, 50)
    assert len(tokenizer.encode(cut)) == 50 and text.startswith(cut)
    assert truncate_to_tokens(tokenizer, "mia", 1000) == "mia"


def test_longest_tokens_are_whole_common_words(setup):
    tokenizer, _ = setup
    longest = longest_tokens(tokenizer, 5)
    assert all(len(piece) >= 8 for piece in longest)
    assert all(piece.startswith(" ") for piece in longest)        # each is a word with its leading space
