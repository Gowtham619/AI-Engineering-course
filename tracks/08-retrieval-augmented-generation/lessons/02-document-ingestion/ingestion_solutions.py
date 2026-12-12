"""Solutions for lesson 8.2.

    uv run python tracks/08-retrieval-augmented-generation/lessons/02-document-ingestion/ingestion_solutions.py
"""
from __future__ import annotations

import re

from aicourse.docset import load_docset
from ingestion import Document, ingest


# 1. Tables as sentences -----------------------------------------------------------------------------------------------

def table_to_sentences(product: str, body: str) -> str:
    """'| Weight | 173 g |' -> 'The weight of the Nova phone is 173 g.' Rows become self-contained statements that
    carry the product name, which helps both keyword and embedding retrieval match a question."""
    out = []
    for row in body.splitlines():
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0].lower() not in ("property", "---"):
            out.append(f"The {cells[0].lower()} of the {product} is {cells[1]}.")
        elif not row.startswith("|"):
            out.append(row)
    return " ".join(out)


# 2. Near-duplicate documents ----------------------------------------------------------------------------------------------

def shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def near_duplicates(docs: list[Document], threshold: float = 0.8) -> list[tuple[str, str, float]]:
    """Pairs of documents whose word 5-grams overlap by at least `threshold` (Jaccard): old versions, mirrors,
    the same page in two formats. Index one copy, or answers will cite both and disagree."""
    sets = {d.id: shingles(" ".join(b for _, b in d.sections)) for d in docs}
    ids = sorted(sets)
    pairs = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            j = len(sets[a] & sets[b]) / len(sets[a] | sets[b])
            if j >= threshold:
                pairs.append((a, b, round(j, 3)))
    return pairs


if __name__ == "__main__":
    docset = load_docset()
    docs = ingest(docset)
    doc = docs[0]
    print(table_to_sentences(doc.metadata["product"], dict(doc.sections)["Specifications"]))
    copy = Document("copy-of-" + doc.id, doc.title, [(h, b.replace("Contact support", "Call us")) for h, b in doc.sections])
    print("near-duplicates:", near_duplicates(docs + [copy]))
