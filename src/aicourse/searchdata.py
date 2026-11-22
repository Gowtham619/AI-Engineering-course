"""A generated search benchmark: a product help centre, queries, and graded relevance judgements.

Real retrieval benchmarks (BEIR, MS MARCO) need downloads. This one is built
from a seed, so it is offline and identical everywhere, and it has the
property that makes search interesting: the words in a query are often not
the words in the document that answers it.

    from aicourse.searchdata import load_benchmark
    bench = load_benchmark()
    bench.docs["d0001"], bench.queries["test"][0], bench.qrels["q0001"]

Relevance grades: 2 = answers the query; 1 = same product and the question is
related (a general page on the topic); 0 = not judged relevant.

Query types:
  keyword    uses the same word for the topic as the answering document
  paraphrase uses a different word or phrasing for the topic (vocabulary mismatch)
  code       names the product only by its model code, such as NV-2041
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

BRANDS = ["Nova", "Atlas", "Orbit", "Pulse", "Quill", "Ridge", "Sable", "Terra", "Umbra", "Vela",
          "Zephyr", "Lumen", "Cobalt", "Ember", "Fjord", "Gale", "Harbor", "Ivy", "Juno", "Kestrel"]
KINDS = ["phone", "watch", "router", "speaker", "tablet", "camera", "earbuds", "laptop"]

# Each topic: a set of interchangeable phrasings, and context words that tend to appear with it.
TOPICS = {
    "battery": (["battery life", "charge duration", "runtime on a charge"], ["hours", "charging", "power", "full"]),
    "warranty": (["warranty", "guarantee", "repair coverage"], ["months", "defects", "claim", "repair"]),
    "price": (["price", "cost", "retail amount"], ["dollars", "pay", "purchase", "buy"]),
    "reset": (["factory reset", "restore to defaults", "wipe and restart"], ["settings", "button", "hold", "erase"]),
    "returns": (["returns", "sending it back", "money-back window"], ["days", "receipt", "original", "packaging"]),
    "shipping": (["shipping", "delivery", "postage"], ["courier", "address", "arrive", "tracking"]),
    "water": (["water resistance", "waterproofing", "splash protection"], ["rain", "submerge", "rating", "wet"]),
    "pairing": (["bluetooth pairing", "connecting a device", "linking accessories"], ["devices", "signal", "pair", "nearby"]),
    "display": (["screen brightness", "display settings", "panel brightness"], ["brightness", "nits", "colour", "sunlight"]),
    "update": (["firmware update", "software upgrade", "system patch"], ["version", "install", "download", "latest"]),
}
QUESTION_FORMS = {
    "battery": ["how long does the {p} {t} last", "what is the {t} of the {p}"],
    "warranty": ["what {t} does the {p} have", "how long is the {p} {t}"],
    "price": ["what is the {t} of the {p}", "{p} {t}"],
    "reset": ["how do I do a {t} on the {p}", "{p} {t} steps"],
    "returns": ["what is the {t} policy for the {p}", "{p} {t}"],
    "shipping": ["how does {t} work for the {p}", "{p} {t} time"],
    "water": ["does the {p} have {t}", "{p} {t}"],
    "pairing": ["help with {t} on the {p}", "{p} {t}"],
    "display": ["how do I change {t} on the {p}", "{p} {t}"],
    "update": ["how do I install a {t} on the {p}", "{p} {t}"],
}
FILLER = ["This article applies to all regions.", "Keep your device up to date for the best experience.",
          "Contact support if the steps below do not help.", "Images are for illustration only.",
          "Some features depend on your account settings.", "We review this page regularly."]


@dataclass(frozen=True)
class Product:
    name: str           # "Nova phone"
    code: str           # "NV-2041"
    split: str          # "train", "dev" or "test": which query set asks about it


@dataclass
class Benchmark:
    docs: dict[str, str]                                   # doc id -> text (title on the first line)
    queries: dict[str, list[tuple[str, str]]]              # split -> [(query id, text)]
    qrels: dict[str, dict[str, int]]                       # query id -> {doc id: grade}
    query_types: dict[str, str]                            # query id -> keyword | paraphrase | code
    products: list[Product] = field(default_factory=list)

    def query_text(self, query_id: str) -> str:
        return next(text for split in self.queries.values() for qid, text in split if qid == query_id)


def _products(rng: random.Random, n: int) -> list[Product]:
    names = [f"{b} {k}" for b in BRANDS for k in KINDS]
    rng.shuffle(names)
    products = []
    for i, name in enumerate(names[:n]):
        code = f"{name[:2].upper()}-{rng.randrange(1000, 10000)}"
        split = "test" if i % 5 in (0, 1) else "dev" if i % 5 == 2 else "train"
        products.append(Product(name, code, split))
    return products


def load_benchmark(n_products: int = 60, seed: int = 0) -> Benchmark:
    rng = random.Random(seed)
    products = _products(rng, n_products)
    docs: dict[str, str] = {}
    answer_doc: dict[tuple[str, str], str] = {}
    doc_phrase: dict[tuple[str, str], str] = {}

    def add(text: str) -> str:
        doc_id = f"d{len(docs):04d}"
        docs[doc_id] = text
        return doc_id

    for p in products:
        for topic, (phrases, context) in TOPICS.items():
            phrase = rng.choice(phrases)
            words = rng.sample(context, 3)
            body = [f"The {phrase} of the {p.name} ({p.code}) is described here.",
                    f"Details cover {words[0]}, {words[1]} and {words[2]}.", rng.choice(FILLER), rng.choice(FILLER)]
            rng.shuffle(body[1:])
            answer_doc[(p.name, topic)] = add(f"{p.name}: {phrase}\n" + " ".join(body))
            doc_phrase[(p.name, topic)] = phrase
    general = {}
    for topic, (phrases, context) in TOPICS.items():
        for phrase in phrases:                             # one general page per phrasing
            general.setdefault(topic, []).append(
                add(f"About {phrase}\nGeneral information on {phrase} for every product: "
                    f"{', '.join(context)}. " + rng.choice(FILLER)))
    for _ in range(n_products * 3):                       # distractors: comparisons that name two products
        a, b = rng.sample(products, 2)
        topic = rng.choice(list(TOPICS))
        phrase = rng.choice(TOPICS[topic][0])
        add(f"{a.name} or {b.name}?\nA comparison of the {a.name} and the {b.name}: design, size and "
            f"{phrase} are discussed in a review style. {rng.choice(FILLER)}")

    queries: dict[str, list[tuple[str, str]]] = {"train": [], "dev": [], "test": []}
    qrels: dict[str, dict[str, int]] = {}
    types: dict[str, str] = {}
    for p in products:
        for topic, (phrases, _) in TOPICS.items():
            used = doc_phrase[(p.name, topic)]
            other = rng.choice([x for x in phrases if x != used])
            for kind, phrase, named in (("keyword", used, p.name), ("paraphrase", other, p.name),
                                        ("code", rng.choice(phrases), p.code)):
                text = rng.choice(QUESTION_FORMS[topic]).format(p=named, t=phrase)
                qid = f"q{len(qrels):04d}"
                queries[p.split].append((qid, text))
                judgements = {answer_doc[(p.name, topic)]: 2}
                judgements.update({g: 1 for g in general[topic]})
                qrels[qid] = judgements
                types[qid] = kind
    return Benchmark(docs, queries, qrels, types, products)
