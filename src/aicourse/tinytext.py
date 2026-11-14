"""A generated corpus of very short stories, for training small language models.

Real corpora need a download. This one is produced from a seed, so it is
available offline and identical on every run. The stories are simple, but
they have the property that makes language modelling interesting: later
words depend on earlier ones. A character's name, the matching pronoun and
the object they found all recur further on.

    from aicourse.tinytext import generate_stories
    text = generate_stories(2_000)
"""
from __future__ import annotations

import random

CHARACTERS = [
    ("mia", "she", "her"), ("tom", "he", "his"), ("lily", "she", "her"), ("sam", "he", "his"),
    ("anna", "she", "her"), ("ben", "he", "his"), ("zoe", "she", "her"), ("max", "he", "his"),
]
ANIMALS = ["cat", "dog", "fox", "bear", "rabbit", "mouse", "bird", "frog"]
PLACES = ["forest", "garden", "village", "meadow", "farm", "town"]
OBJECTS = ["ball", "key", "book", "hat", "stone", "shell", "bell", "kite"]
COLOURS = ["red", "blue", "green", "yellow", "tiny", "shiny", "old"]
FEELINGS = ["happy", "curious", "proud", "excited", "surprised"]
FRIEND_ACTIONS = ["showed it to", "gave it to", "hid it from", "shared it with"]
ENDINGS = [
    "they played together until the sun went down.",
    "they laughed and went home for dinner.",
    "it was the best day of the week.",
    "after that they were friends forever.",
]


def make_story(rng: random.Random) -> str:
    name, pronoun, possessive = rng.choice(CHARACTERS)
    animal, friend_animal = rng.sample(ANIMALS, 2)
    place = rng.choice(PLACES)
    colour, thing = rng.choice(COLOURS), rng.choice(OBJECTS)
    feeling = rng.choice(FEELINGS)
    action = rng.choice(FRIEND_ACTIONS)

    openings = [
        f"{name} the {animal} lived in a {place}.",
        f"once there was a {animal} named {name} who lived in a {place}.",
        f"in a quiet {place} lived {name} the {animal}.",
    ]
    findings = [
        f"one day {pronoun} found a {colour} {thing}.",
        f"one morning {pronoun} saw a {colour} {thing} under a tree.",
        f"while walking {pronoun} found a {colour} {thing} in the grass.",
    ]
    reactions = [
        f"{name} was very {feeling}.",
        f"{pronoun} felt {feeling} and picked up the {thing}.",
        f"the {thing} made {name} feel {feeling}.",
    ]
    sharings = [
        f"{pronoun} {action} {possessive} friend the {friend_animal}.",
        f"{name} took the {colour} {thing} and {action} the {friend_animal}.",
    ]
    return " ".join([rng.choice(openings), rng.choice(findings), rng.choice(reactions),
                     rng.choice(sharings), rng.choice(ENDINGS)])


def generate_stories(n: int, seed: int = 0) -> str:
    """n stories, one per line."""
    rng = random.Random(seed)
    return "\n".join(make_story(rng) for _ in range(n)) + "\n"


def train_val_split(text: str, val_fraction: float = 0.1) -> tuple[str, str]:
    """Split on story boundaries, so no story is cut in half or shared between the parts."""
    stories = text.strip().split("\n")
    cut = int(len(stories) * (1 - val_fraction))
    return "\n".join(stories[:cut]) + "\n", "\n".join(stories[cut:]) + "\n"
