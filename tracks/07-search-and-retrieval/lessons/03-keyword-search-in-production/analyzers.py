"""Lesson 7.3: analyzers, the text-processing pipeline that decides what keyword search can match.

    uv run python tracks/07-search-and-retrieval/lessons/03-keyword-search-in-production/analyzers.py

Each analyzer turns text into terms. BM25 (src/aicourse/bm25.py) then ranks
documents by the terms they share with the query. Changing the analyzer
changes what "share" means.
"""
from __future__ import annotations

import json
import random
import re
from collections.abc import Callable

from aicourse.bm25 import BM25
from aicourse.ireval import evaluate
from aicourse.searchdata import TOPICS, Benchmark, load_benchmark

Analyzer = Callable[[str], list[str]]
WORD = re.compile(r"[a-z0-9]+")
CODE = re.compile(r"\b[a-z]{2}-\d{4}\b")
STOP = frozenset("a an and are as at be by do does for from has have how i in is it of on or that the this to "
                 "what when where which who will with my can".split())


# --- Building blocks -----------------------------------------------------------------------------------------------

def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def without_stopwords(terms: list[str]) -> list[str]:
    return [t for t in terms if t not in STOP]


def stem(word: str) -> str:
    """A small suffix-stripping stemmer in the spirit of Porter's: map inflections to one form.
    Deliberately conservative; real systems use Porter2 (Snowball) or a dictionary lemmatizer."""
    if len(word) <= 3 or word.isdigit() or word.endswith(("ss", "us")):
        return word
    for suffix, replacement in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("edly", ""), ("ed", ""), ("ly", ""),
                                ("ment", ""), ("ness", ""), ("ion", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stemmed = word[: len(word) - len(suffix)] + replacement
            return stemmed[:-1] if len(stemmed) > 3 and stemmed[-1] == stemmed[-2] and stemmed[-1] not in "lsz" else stemmed
    return word


def keep_codes(text: str) -> list[str]:
    """Model codes such as LU-7064 as one term, in addition to their parts: an exact match on the whole
    code is far more specific than matches on 'lu' and '7064' separately."""
    return CODE.findall(text.lower())


SYNONYMS = {stem(w): f"topic_{topic}" for topic, (phrases, _) in TOPICS.items()
            for phrase in phrases for w in tokens(phrase) if w not in STOP}
SYNONYM_PHRASES = [(tuple(stem(w) for w in tokens(p) if w not in STOP), f"topic_{topic}")
                   for topic, (phrases, _) in TOPICS.items() for p in phrases]


def add_synonyms(terms: list[str]) -> list[str]:
    """Append a topic term whenever a known phrasing of the topic appears (a synonym rule set)."""
    found = [topic for phrase, topic in SYNONYM_PHRASES
             if any(tuple(terms[i:i + len(phrase)]) == phrase for i in range(len(terms)))]
    return terms + found


def char_ngrams(terms: list[str], n: int = 3) -> list[str]:
    """Overlapping character n-grams of each word, marked so they do not collide with words.
    'lumen' -> '#lu', 'lum', 'ume', 'men', 'en#'. A typo changes only a few of them."""
    grams = []
    for t in terms:
        padded = f"#{t}#"
        grams += [f"~{padded[i:i + n]}" for i in range(len(padded) - n + 1)]
    return grams


# --- Analyzers: combinations of the blocks ---------------------------------------------------------------------------

def make_analyzer(stopwords: bool = False, stemming: bool = False, codes: bool = False, synonyms: bool = False,
                  ngrams: bool = False) -> Analyzer:
    def analyze(text: str) -> list[str]:
        terms = tokens(text)
        if stopwords:
            terms = without_stopwords(terms)
        if stemming:
            terms = [stem(t) for t in terms]
        out = list(terms)
        if codes:
            out += keep_codes(text)
        if synonyms:
            out = add_synonyms(out)
        if ngrams:
            out += char_ngrams(terms)
        return out
    return analyze


CONFIGS = {
    "lowercase + split": {},
    "+ stop words": {"stopwords": True},
    "+ stemming": {"stopwords": True, "stemming": True},
    "+ whole codes": {"stopwords": True, "stemming": True, "codes": True},
    "+ synonyms": {"stopwords": True, "stemming": True, "codes": True, "synonyms": True},
    "+ character 3-grams, same field": {"stopwords": True, "stemming": True, "codes": True, "synonyms": True,
                                        "ngrams": True},
}


class WithNgramField:
    """Typo tolerance done the production way: character n-grams in a separate index, whose score is added
    with a small weight. Exact matches still dominate; n-grams only break ties and rescue misspellings."""

    def __init__(self, docs: dict[str, str], words: Analyzer, weight: float = 0.05) -> None:
        self.words = BM25(analyzer=words).add_all(docs)
        self.grams = BM25(analyzer=lambda text: char_ngrams(tokens(text))).add_all(docs)
        self.weight = weight

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        combined: dict[str, float] = {}
        for doc, score in self.words.search(query, 200):
            combined[doc] = combined.get(doc, 0.0) + score
        for doc, score in self.grams.search(query, 200):
            combined[doc] = combined.get(doc, 0.0) + self.weight * score
        return sorted(combined.items(), key=lambda pair: (-pair[1], pair[0]))[:k]

    def run(self, queries: list[tuple[str, str]], k: int = 100) -> dict[str, list[str]]:
        return {q: [d for d, _ in self.search(t, k)] for q, t in queries}


def edit_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment): insertions, deletions, substitutions and
    swaps of two adjacent letters each cost 1."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


class FuzzyQuery:
    """Typo tolerance by query rewriting: a query term that is not in the index is replaced by the indexed
    terms within one edit (two for words of eight letters or more), the rule Elasticsearch calls
    fuzziness AUTO. Known terms are never touched."""

    def __init__(self, docs: dict[str, str], analyzer: Analyzer) -> None:
        self.index = BM25(analyzer=analyzer).add_all(docs)
        self.analyzer = analyzer
        self.vocabulary = sorted(self.index.postings)

    def correct(self, query: str) -> str:
        words = []
        for word in tokens(query):
            if word in self.index.postings or stem(word) in self.index.postings or len(word) < 4:
                words.append(word)
                continue
            limit = 2 if len(word) >= 8 else 1
            close = [v for v in self.vocabulary if abs(len(v) - len(word)) <= limit and edit_distance(word, v) <= limit]
            words.append(min(close, key=lambda v: (edit_distance(word, v), -len(self.index.postings[v]))) if close else word)
        return " ".join(words)

    def run(self, queries: list[tuple[str, str]], k: int = 100) -> dict[str, list[str]]:
        return self.index.run([(q, self.correct(t)) for q, t in queries], k)


def evaluate_run(bench: Benchmark, queries: list[tuple[str, str]], run: dict[str, list[str]]) -> dict[str, float]:
    out = {"all": evaluate(run, bench.qrels, 10, [q for q, _ in queries])["ndcg@10"]}
    for kind in ("keyword", "paraphrase", "code"):
        chosen = [q for q, _ in queries if bench.query_types[q] == kind]
        if chosen:
            out[kind] = evaluate(run, bench.qrels, 10, chosen)["ndcg@10"]
    return out


def add_typo(query: str, rng: random.Random) -> str:
    """Misspell the product name: swap two adjacent letters in its first word (Lumen -> Lmuen)."""
    words = query.split()
    candidates = [i for i, w in enumerate(words) if w[:1].isupper() and len(w) >= 4]
    if not candidates:
        return query
    i = rng.choice(candidates)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def evaluate_config(bench: Benchmark, queries: list[tuple[str, str]], analyzer: Analyzer,
                    field_weights: dict[str, float] | None = None) -> dict[str, float]:
    docs = bench.docs if field_weights is None else {
        d: {"title": t.split("\n", 1)[0], "body": t.split("\n", 1)[1]} for d, t in bench.docs.items()}
    return evaluate_run(bench, queries, BM25(analyzer=analyzer, field_weights=field_weights).add_all(docs).run(queries))


# --- The same choices in production systems --------------------------------------------------------------------------------

OPENSEARCH_INDEX = {
    "settings": {"analysis": {
        "filter": {"product_synonyms": {"type": "synonym_graph",
                                        "synonyms": ["battery life, charge duration, runtime on a charge",
                                                     "warranty, guarantee, repair coverage"]}},
        "analyzer": {"help_text": {"type": "custom", "tokenizer": "standard",
                                   "filter": ["lowercase", "stop", "porter_stem"]},
                     "help_query": {"type": "custom", "tokenizer": "standard",
                                    "filter": ["lowercase", "stop", "product_synonyms", "porter_stem"]}}}},
    "mappings": {"properties": {
        "title": {"type": "text", "analyzer": "help_text", "search_analyzer": "help_query"},
        "body": {"type": "text", "analyzer": "help_text", "search_analyzer": "help_query"},
        "code": {"type": "keyword"}}},
}
OPENSEARCH_QUERY = {"query": {"multi_match": {"query": "charge duration Lumen laptop",
                                              "fields": ["title^2", "body"], "fuzziness": "AUTO"}}}
POSTGRES = """
ALTER TABLE articles ADD COLUMN search tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', title), 'A') || setweight(to_tsvector('english', body), 'B')) STORED;
CREATE INDEX articles_search ON articles USING GIN (search);
SELECT id, ts_rank_cd(search, query) AS rank
FROM articles, websearch_to_tsquery('english', 'charge duration Lumen laptop') AS query
WHERE search @@ query ORDER BY rank DESC LIMIT 10;
"""


if __name__ == "__main__":
    bench = load_benchmark()
    dev = bench.queries["dev"]
    print(f"nDCG@10 on {len(dev)} development queries, adding one analyzer stage at a time:\n")
    best = make_analyzer(**CONFIGS["+ synonyms"])
    print(f"{'analyzer':34} {'all':>6} {'keyword':>8} {'paraphrase':>11} {'code':>6}")
    for label, options in CONFIGS.items():
        r = evaluate_config(bench, dev, make_analyzer(**options))
        print(f"{label:34} {r['all']:>6.3f} {r['keyword']:>8.3f} {r['paraphrase']:>11.3f} {r['code']:>6.3f}")
    r = evaluate_run(bench, dev, WithNgramField(bench.docs, best, weight=0.2).run(dev))
    print(f"{'+ character 3-grams, own field':34} {r['all']:>6.3f} {r['keyword']:>8.3f} {r['paraphrase']:>11.3f} {r['code']:>6.3f}")

    print("\nfield weighting (title vs body), with the '+ synonyms' analyzer:")
    for weights in (None, {"title": 1.0, "body": 1.0}, {"title": 3.0, "body": 1.0}):
        print(f"  {str(weights):32} {evaluate_config(bench, dev, best, weights)['all']:.3f}")

    rng = random.Random(0)
    typos = [(q, add_typo(t, rng)) for q, t in dev if bench.query_types[q] != "code"]
    print(f"\nqueries with a misspelled product name (e.g. {typos[0][1]!r}):")
    originals = [(q, bench.query_text(q)) for q, _ in typos]
    for label, system in (("words only", BM25(analyzer=best).add_all(bench.docs)),
                          ("words + 3-gram field", WithNgramField(bench.docs, best, weight=0.05)),
                          ("edit-distance rewrite", FuzzyQuery(bench.docs, best))):
        clean, broken = evaluate_run(bench, originals, system.run(originals)), evaluate_run(bench, typos, system.run(typos))
        print(f"  {label:22} clean {clean['all']:.3f}, misspelled {broken['all']:.3f}")

    print("\nthe stemmer:", {w: stem(w) for w in ("costs", "cost", "connecting", "connected", "batteries", "settings")})
    print("OpenSearch query:", json.dumps(OPENSEARCH_QUERY))
