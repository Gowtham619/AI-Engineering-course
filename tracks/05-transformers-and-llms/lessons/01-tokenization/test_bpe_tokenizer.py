import pytest

from aicourse.tinytext import generate_stories
from bpe_tokenizer import BPETokenizer, merge, pair_counts


def test_pair_counts_and_merge():
    sequences = {(1, 2, 3, 1, 2): 1, (1, 2): 3}
    counts = pair_counts(sequences)
    assert counts[(1, 2)] == 5 and counts[(2, 3)] == 1          # weighted by chunk frequency
    assert merge((1, 2, 3, 1, 2), (1, 2), 9) == (9, 3, 9)
    assert merge((1, 1, 1), (1, 1), 9) == (9, 1)                # left to right, no overlap


def test_training_worked_example():
    # "aaabdaaabac": the most frequent pair is "aa", then "ab", then their combination.
    tokenizer = BPETokenizer()
    tokenizer.train("aaabdaaabac", vocab_size=259)
    assert [tokenizer.vocab[i] for i in (256, 257, 258)] == [b"aa", b"ab", b"aaab"]
    assert tokenizer.encode("aaabdaaabac") == [258, 100, 258, 97, 99]      # 11 bytes became 5 tokens
    assert tokenizer.decode([258, 100, 258, 97, 99]) == "aaabdaaabac"


def test_untrained_tokenizer_is_just_bytes():
    tokenizer = BPETokenizer()
    assert tokenizer.encode("hi") == [104, 105] and len(tokenizer) == 256
    with pytest.raises(ValueError):
        tokenizer.train("abc", vocab_size=100)


@pytest.fixture(scope="module")
def trained():
    text = generate_stories(1_000)
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=512)
    return tokenizer, text


def test_round_trip_is_lossless(trained):
    tokenizer, text = trained
    assert tokenizer.decode(tokenizer.encode(text)) == text
    for sample in ["Capital Letters, punctuation!?", "héllo wörld 🙂", "tabs\tand\nnewlines  and   spaces", ""]:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample    # any text at all, seen or not


def test_a_larger_vocabulary_means_fewer_tokens(trained):
    _, text = trained
    lengths = []
    for vocab_size in (256, 300, 512):
        tokenizer = BPETokenizer()
        tokenizer.train(text, vocab_size)
        assert len(tokenizer) == vocab_size
        lengths.append(len(tokenizer.encode(text)))
    assert lengths[0] == len(text) and lengths[0] > lengths[1] > lengths[2]
    assert len(text) / lengths[2] > 3.5                                # several characters per token


def test_common_words_become_single_tokens_and_rare_ones_are_split(trained):
    tokenizer, _ = trained
    assert tokenizer.token_strings(" the") == [" the"]
    assert tokenizer.token_strings(" rabbit") == [" rabbit"]
    pieces = tokenizer.token_strings(" astronaut")
    assert len(pieces) > 3 and "".join(pieces) == " astronaut"


def test_leading_space_is_part_of_the_token(trained):
    tokenizer, _ = trained
    assert tokenizer.encode(" the") != tokenizer.encode("the")
    assert len(tokenizer.encode(" the")) == 1


def test_tokens_never_cross_word_boundaries(trained):
    tokenizer, text = trained
    for token_id in range(256, len(tokenizer)):
        piece = tokenizer.vocab[token_id].decode()
        assert " " not in piece[1:]                                    # a space can only be the first character


def test_training_is_deterministic(trained):
    tokenizer, text = trained
    again = BPETokenizer()
    again.train(text, vocab_size=512)
    assert again.merges == tokenizer.merges


def test_special_tokens_are_never_split(trained):
    tokenizer, _ = trained
    end = tokenizer.add_special_token("<|endoftext|>")
    ids = tokenizer.encode("mia found a ball.<|endoftext|>tom found a key.")
    assert ids.count(end) == 1
    assert tokenizer.decode(ids) == "mia found a ball.<|endoftext|>tom found a key."
    assert len(tokenizer.encode("<|endoftext|>")) == 1


def test_save_and_load(trained, tmp_path):
    tokenizer, text = trained
    tokenizer.save(tmp_path / "tokenizer.json")
    restored = BPETokenizer.load(tmp_path / "tokenizer.json")
    sample = text[:500] + " unseen wörds"
    assert restored.encode(sample) == tokenizer.encode(sample)
    assert len(restored) == len(tokenizer)


def test_decoding_token_by_token_can_break_multibyte_characters():
    tokenizer = BPETokenizer()
    ids = tokenizer.encode("é")                       # two bytes in UTF-8
    assert len(ids) == 2
    assert tokenizer.decode(ids) == "é"               # decoded together: correct
    assert "".join(tokenizer.decode([i]) for i in ids) != "é"   # decoded one at a time: garbage
