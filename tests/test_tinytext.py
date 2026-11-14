import random

from aicourse.tinytext import CHARACTERS, generate_stories, make_story, train_val_split


def test_stories_are_reproducible_and_one_per_line():
    text = generate_stories(50)
    assert text == generate_stories(50) and text != generate_stories(50, seed=1)
    assert text.endswith("\n") and len(text.strip().split("\n")) == 50
    assert set(text) <= set("abcdefghijklmnopqrstuvwxyz .\n")


def test_each_story_keeps_its_character_and_pronoun_consistent():
    rng = random.Random(0)
    pronouns = {name: pronoun for name, pronoun, _ in CHARACTERS}
    for _ in range(200):
        story = make_story(rng)
        words = story.replace(".", "").split()
        names = [w for w in words if w in pronouns]
        assert len(set(names)) == 1                          # one main character per story
        other = {"he", "she"} - {pronouns[names[0]]}
        assert not other & set(words)                        # never the wrong pronoun


def test_the_corpus_is_small_but_varied():
    text = generate_stories(2_000)
    stories = text.strip().split("\n")
    assert len(set(stories)) > 1_990                         # almost no exact repeats
    vocabulary = set(text.replace(".", " ").split())
    assert 80 < len(vocabulary) < 150


def test_split_keeps_stories_whole():
    text = generate_stories(100)
    train, val = train_val_split(text)
    assert len(train.strip().split("\n")) == 90 and len(val.strip().split("\n")) == 10
    assert train + val == text
