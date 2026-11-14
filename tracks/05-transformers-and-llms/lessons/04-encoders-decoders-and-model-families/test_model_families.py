import pytest

torch = pytest.importorskip("torch")

from aicourse.tinygpt import GPT, GPTConfig, train_gpt  # noqa: E402
from model_families import (MASK, NAMES, Encoder, EncoderBlock, decoder_fill_accuracy,  # noqa: E402
                            encoder_fill_accuracy, mask_tokens, name_is_repeated, name_span, prepare,
                            train_encoder)

CONFIG = GPTConfig(vocab_size=60, context=16, n_layer=2, n_head=2, d_model=32)


@pytest.fixture(scope="module")
def data():
    return prepare(n_stories=300, vocab_size=400)


def test_an_encoder_position_sees_tokens_on_both_sides():
    torch.manual_seed(0)
    encoder = Encoder(CONFIG).eval()
    a = torch.randint(0, 60, (1, 12))
    b = a.clone()
    b[0, 10] = (b[0, 10] + 1) % 60
    assert not torch.allclose(encoder(a)[0, 2], encoder(b)[0, 2], atol=1e-5)     # a later token changed position 2
    assert encoder(a).shape == (1, 12, 60) and encoder.hidden(a).shape == (1, 12, 32)


def test_the_same_block_with_a_causal_mask_does_not_look_ahead():
    torch.manual_seed(0)
    block = EncoderBlock(CONFIG, causal=True).eval()
    a = torch.randn(1, 12, 32)
    b = a.clone()
    b[0, 10] += 1
    assert torch.allclose(block(a)[0, :10], block(b)[0, :10], atol=1e-5)


def test_mask_tokens_follows_the_80_10_10_rule():
    tokens = torch.randint(0, 500, (200, 64))
    corrupted, chosen = mask_tokens(tokens, mask_id=511, vocab_size=512,
                                    generator=torch.Generator().manual_seed(0), rate=0.15)
    assert chosen.float().mean().item() == pytest.approx(0.15, abs=0.01)
    assert torch.equal(corrupted[~chosen], tokens[~chosen])                      # unchosen positions are untouched
    masked = (corrupted[chosen] == 511).float().mean().item()
    unchanged = (corrupted[chosen] == tokens[chosen]).float().mean().item()
    assert masked == pytest.approx(0.8, abs=0.03) and unchanged == pytest.approx(0.1, abs=0.03)


def test_mask_token_is_a_single_new_id(data):
    tokenizer, mask_id, _, _ = data
    assert len(tokenizer) == 400 and mask_id == 399 and tokenizer.encode(MASK) == [399]


def test_name_span_finds_the_first_mention(data):
    tokenizer = data[0]
    tokens, start, end = name_span(tokenizer, "once there was a fox named mia who lived in a town. mia was happy.")
    assert tokenizer.decode(tokens[start:end]) == " mia"
    tokens, start, end = name_span(tokenizer, "tom the dog lived in a farm.")
    assert start == 0 and tokenizer.decode(tokens[start:end]) == "tom"
    assert name_is_repeated("mia the cat lived in a town. mia was happy.")
    assert not name_is_repeated("mia the cat lived in a town. she was happy.")
    assert len(NAMES) == 8


def test_masked_training_lowers_the_loss_and_accuracies_are_fractions(data):
    tokenizer, mask_id, train_data, stories = data
    config = GPTConfig(vocab_size=len(tokenizer), context=64, n_layer=2, n_head=2, d_model=48)
    torch.manual_seed(0)
    encoder = Encoder(config)
    losses = train_encoder(encoder, train_data, mask_id, steps=150)
    assert sum(losses[-10:]) / 10 < 0.85 * sum(losses[:10]) / 10
    assert 0 <= encoder_fill_accuracy(encoder, tokenizer, mask_id, stories[:10]) <= 1
    torch.manual_seed(0)
    decoder = GPT(config)
    train_gpt(decoder, train_data, None, steps=50, eval_every=50)
    assert 0 <= decoder_fill_accuracy(decoder, tokenizer, stories[:10]) <= 1
    assert decoder_fill_accuracy(decoder, tokenizer, ["tom the dog lived in a farm."]) == 0   # nothing to ask
