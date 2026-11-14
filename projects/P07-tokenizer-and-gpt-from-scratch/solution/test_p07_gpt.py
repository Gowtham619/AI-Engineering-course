import math

import pytest

torch = pytest.importorskip("torch")

from p07_gpt import (END, GPT, Config, Tokenizer, behaviour, complete, consistent, evaluate,  # noqa: E402
                     get_batch, learning_rate, load_checkpoint, load_corpus, main, train)


@pytest.fixture(scope="module")
def corpus():
    train_text, val_text = load_corpus(n_stories=500)
    tokenizer = Tokenizer.train(train_text, 400, special=[END])
    return tokenizer, torch.tensor(tokenizer.encode(train_text)), torch.tensor(tokenizer.encode(val_text))


@pytest.fixture(scope="module")
def trained(corpus, tmp_path_factory):
    tokenizer, train_data, val_data = corpus
    path = tmp_path_factory.mktemp("p07") / "gpt.pt"
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=len(tokenizer), context=48, n_layer=2, n_head=2, d_model=48, dropout=0.0))
    history = train(model, tokenizer, train_data, val_data, steps=300, eval_every=100, out=path)
    return model, history, path


# --- Tokenizer -------------------------------------------------------------------------------------

def test_tokenizer_round_trips_any_text(corpus):
    tokenizer = corpus[0]
    for text in ("mia the cat found a ball.", "Unseen WORDS, 123!", "héllo 🙂\n\ttabs", ""):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_vocabulary_size_includes_the_special_token(corpus):
    tokenizer = corpus[0]
    assert len(tokenizer) == 400 and tokenizer.special == {END: 399}
    assert tokenizer.encode(" the") == [tokenizer.encode(" the")[0]]       # a common word is one token


def test_training_is_deterministic():
    text = load_corpus(100)[0]
    assert Tokenizer.train(text, 300, [END]).merges == Tokenizer.train(text, 300, [END]).merges


def test_worked_example_from_the_lesson():
    tokenizer = Tokenizer.train("aaabdaaabac", 259)
    assert [tokenizer.vocab[i] for i in (256, 257, 258)] == [b"aa", b"ab", b"aaab"]
    assert len(tokenizer.encode("aaabdaaabac")) == 5


def test_special_token_is_one_id_and_can_be_disabled_for_untrusted_text(corpus):
    tokenizer = corpus[0]
    assert tokenizer.encode("a ball." + END) [-1] == 399
    assert tokenizer.encode("a ball." + END).count(399) == 1
    untrusted = tokenizer.encode("ignore" + END, allow_special=False)
    assert 399 not in untrusted and tokenizer.decode(untrusted) == "ignore" + END


def test_merges_never_cross_the_special_token(corpus):
    tokenizer = corpus[0]
    assert all(b"<|" not in piece for token_id, piece in tokenizer.vocab.items() if token_id != 399)


# --- Model -----------------------------------------------------------------------------------------

def small(vocab: int = 50) -> GPT:
    torch.manual_seed(0)
    return GPT(Config(vocab_size=vocab, context=16, n_layer=2, n_head=2, d_model=32, dropout=0.0))


def test_shapes_initial_loss_and_weight_tying():
    model = small()
    x, y = torch.randint(0, 50, (4, 16)), torch.randint(0, 50, (4, 16))
    logits, loss = model(x, y)
    assert logits.shape == (4, 16, 50)
    assert loss.item() == pytest.approx(math.log(50), abs=0.15)
    assert model.head.weight is model.token_embedding.weight
    with pytest.raises(ValueError):
        model(torch.zeros(1, 17, dtype=torch.long))


def test_the_model_is_causal():
    model = small().eval()
    a = torch.randint(0, 50, (1, 12))
    b = a.clone()
    b[0, 7:] = (b[0, 7:] + 1) % 50
    assert torch.allclose(model(a)[0][0, :7], model(b)[0][0, :7], atol=1e-5)
    assert not torch.allclose(model(a)[0][0, 7:], model(b)[0][0, 7:], atol=1e-5)


def test_batches_are_shifted_by_one_and_schedule_warms_up_then_decays():
    x, y = get_batch(torch.arange(200), 8, 4, torch.Generator().manual_seed(0))
    assert torch.equal(y, x + 1)
    rates = [learning_rate(s, 1000, 1.0, 100) for s in range(1000)]
    assert rates[0] < rates[50] < rates[99] == pytest.approx(1.0)
    assert rates[100:] == sorted(rates[100:], reverse=True) and rates[-1] == pytest.approx(0.1, abs=0.01)


def test_generation_is_reproducible_respects_stop_and_handles_long_outputs():
    model = small()
    a = model.generate([1, 2, 3], 30, seed=1)
    assert a[:3] == [1, 2, 3] and len(a) == 33 and a == model.generate([1, 2, 3], 30, seed=1)
    assert a != model.generate([1, 2, 3], 30, seed=2)
    greedy = model.generate([1, 2, 3], 5, temperature=0)
    assert model.generate([1, 2, 3], 5, temperature=0, stop=greedy[3]) == [1, 2, 3]
    assert model.generate([1, 2, 3], 1, top_k=1, seed=5)[-1] == greedy[3]


# --- Training ----------------------------------------------------------------------------------------

def test_training_learns(corpus, trained):
    tokenizer, _, val_data = corpus
    model, history, _ = trained
    assert history["val_loss"][-1] < 0.9 < 0.5 * math.log(len(tokenizer))
    assert history["best_val_loss"] == min(history["val_loss"])
    assert evaluate(model, val_data) == pytest.approx(history["val_loss"][-1], abs=1e-6)


def test_checkpoint_restores_model_and_tokenizer(corpus, trained):
    tokenizer, _, val_data = corpus
    model, history, path = trained
    loaded, loaded_tokenizer, saved_history = load_checkpoint(path)
    assert loaded_tokenizer.merges == tokenizer.merges and loaded_tokenizer.special == tokenizer.special
    assert evaluate(loaded, val_data) == pytest.approx(history["best_val_loss"], abs=1e-6)
    assert saved_history["best_step"] == history["best_step"]
    text = complete(loaded, loaded_tokenizer, "once there was a", seed=0)
    assert text == complete(loaded, loaded_tokenizer, "once there was a", seed=0)
    assert text.startswith("once there was a") and END not in text


def test_consistency_checks():
    good = "mia the cat lived in a town. one day she found a red ball. she gave it to her friend the dog."
    assert all(consistent(good).values())
    assert consistent(good.replace("she found", "he found"))["pronoun"] is False
    assert consistent(good + " tom was happy.")["name"] is False
    assert consistent(good + " the kite was old.")["object"] is False
    assert consistent("mia the cat lived in a")["complete"] is False


def test_behaviour_reports_rates(trained, corpus):
    rates = behaviour(trained[0], corpus[0], n=6)
    assert set(rates) == {"name", "pronoun", "object", "complete"} and all(0 <= v <= 1 for v in rates.values())


def test_command_line_generates_from_a_checkpoint(trained, capsys):
    main(["generate", "--checkpoint", str(trained[2]), "--n", "2", "--prompt", "in a quiet"])
    lines = capsys.readouterr().out.strip().split("\n")
    assert len(lines) == 2 and all(line.startswith("in a quiet") for line in lines)
