import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import GPTConfig  # noqa: E402
from model_families import Encoder, prepare  # noqa: E402
from model_families_solutions import attention_pattern, embed, nearest, training_signal  # noqa: E402


def test_attention_patterns():
    assert attention_pattern("encoder", 4).all() and attention_pattern("encoder", 4).shape == (4, 4)
    decoder = attention_pattern("decoder", 0, 4)
    assert decoder.tolist() == torch.tril(torch.ones(4, 4)).bool().tolist()
    both = attention_pattern("encoder-decoder", source=3, target=2)
    assert both.shape == (2, 5)
    assert both[:, :3].all()                                   # every target position sees the whole source
    assert both[0, 3:].tolist() == [True, False]               # but only its own past in the target
    with pytest.raises(ValueError):
        attention_pattern("other", 3)


def test_training_signal():
    assert training_signal("causal", 64) == 64
    assert training_signal("masked", 64) == pytest.approx(9.6)
    assert training_signal("masked", 100, 0.3) == pytest.approx(30)


def test_embed_and_nearest():
    tokenizer, _, _, stories = prepare(n_stories=100, vocab_size=300)
    torch.manual_seed(0)
    encoder = Encoder(GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=1, n_head=2, d_model=32))
    vectors = embed(encoder, tokenizer, stories[:5])
    assert vectors.shape == (5, 32)
    assert nearest(encoder, tokenizer, stories[2], stories[:5], k=1) == [2]    # a text is nearest to itself
    assert len(nearest(encoder, tokenizer, stories[0], stories[:5], k=10)) == 5
