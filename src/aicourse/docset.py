"""A generated documentation set with known answers, for RAG lessons.

User guides for 30 products, each with a specification table and sections on
battery, warranty, reset and compatibility. Every fact is generated, so every
question has a checkable answer and a known supporting section. Compatibility
sections link products to each other, which makes multi-hop questions possible:
"How long does the battery last on the product that shares a charger with X?"

The same guide can be rendered three ways, as real documentation arrives:
Markdown (clean), HTML (with navigation and footer boilerplate) and text
extracted from a PDF (page headers and footers, hyphenated line breaks, tables
flattened into columns of spaces).

    from aicourse.docset import load_docset
    ds = load_docset()
    ds.guides["nova-phone"].markdown(), ds.questions[0]
"""
from __future__ import annotations

import random
import textwrap
from dataclasses import dataclass, field

BRANDS = ["Nova", "Atlas", "Orbit", "Pulse", "Quill", "Ridge", "Sable", "Terra", "Umbra", "Vela", "Zephyr", "Lumen",
          "Cobalt", "Ember", "Fjord"]
KINDS = ["phone", "watch", "tablet", "speaker", "camera", "earbuds"]
CHARGERS = ["QuickVolt 20", "QuickVolt 45", "PowerDock Mini", "PowerDock Pro", "SolarPad", "MagCharge"]
ACCESSORIES = ["Travel Case", "Stylus Pen", "Sport Band", "Desk Stand", "Lens Kit", "Ear Tips"]

# attribute -> (section, how questions ask for it, how answers are written)
ATTRIBUTES = {
    "battery": ("Battery and charging", ["how long does the battery of the {p} last",
                                         "what is the battery life of the {p}",
                                         "how many hours does a full charge of the {p} last"], "{v} hours"),
    "charge_time": ("Battery and charging", ["how long does the {p} take to charge",
                                             "what is the charging time of the {p}"], "{v} minutes"),
    "warranty": ("Warranty", ["how long is the warranty on the {p}", "what warranty does the {p} come with",
                              "for how many months is the {p} guaranteed"], "{v} months"),
    "reset": ("Reset", ["how long should I hold the power button to reset the {p}",
                        "how do I reset the {p}"], "{v} seconds"),
    "weight": ("Specifications", ["how much does the {p} weigh", "what is the weight of the {p}"], "{v} g"),
    "water": ("Specifications", ["what is the water resistance rating of the {p}",
                                 "is the {p} waterproof"], "{v}"),
    "price": ("Specifications", ["how much does the {p} cost", "what is the price of the {p}"], "${v}"),
}


@dataclass
class Guide:
    id: str                       # "nova-phone"
    product: str                  # "Nova phone"
    code: str                     # "NV-2041"
    facts: dict[str, object]
    charger: str
    accessory: str
    charger_partner: str | None   # another product that uses the same charger
    updated: str                  # last-updated date, as documentation carries

    def sections(self) -> list[tuple[str, str]]:
        f = self.facts
        partner = (f" It uses the same charger as the {self.charger_partner}." if self.charger_partner else "")
        return [
            ("Overview", f"The {self.product} (model {self.code}) is part of the {self.product.split()[0]} range. "
                         f"This guide covers setup, care and support."),
            ("Specifications", "| Property | Value |\n|---|---|\n"
                               f"| Weight | {f['weight']} g |\n| Water resistance | {f['water']} |\n"
                               f"| Price | ${f['price']} |\n| Model | {self.code} |"),
            ("Battery and charging", f"A full charge of the {self.product} lasts about {f['battery']} hours of normal use. "
                                     f"Charging from empty takes {f['charge_time']} minutes with the {self.charger} charger."),
            ("Warranty", f"The {self.product} comes with a {f['warranty']}-month warranty that covers manufacturing "
                         f"defects. Accidental damage is not covered."),
            ("Reset", f"To reset the {self.product} to factory settings, hold the power button for {f['reset']} seconds "
                      f"until the light flashes twice."),
            ("Compatibility", f"The {self.product} works with the {self.accessory}.{partner}"),
            ("Troubleshooting", "If the device does not turn on, charge it for at least 30 minutes and try again. "
                                "Contact support if the problem continues."),
        ]

    def markdown(self) -> str:
        parts = [f"# {self.product} user guide\n\nLast updated: {self.updated}"]
        parts += [f"## {title}\n\n{body}" for title, body in self.sections()]
        return "\n\n".join(parts) + "\n"

    def html(self) -> str:
        """As a help-centre web page: navigation, cookie banner and footer around the content."""
        def body_html(body: str) -> str:
            if body.startswith("|"):
                rows = [r.strip("|").split("|") for r in body.splitlines() if not r.startswith("|---")]
                cells = "".join("<tr>" + "".join(f"<td>{c.strip()}</td>" for c in r) + "</tr>" for r in rows)
                return f"<table>{cells}</table>"
            return f"<p>{body}</p>"
        sections = "".join(f"<h2>{t}</h2>{body_html(b)}" for t, b in self.sections())
        return ("<!DOCTYPE html><html><head><title>" + self.product + " user guide | Help Centre</title></head><body>"
                "<nav><a href='/'>Home</a> <a href='/products'>Products</a> <a href='/support'>Support</a></nav>"
                "<div class='cookie'>We use cookies to improve your experience. Accept all cookies?</div>"
                f"<main><h1>{self.product} user guide</h1><p class='meta'>Last updated: {self.updated}</p>{sections}</main>"
                "<footer>Copyright 2026 Example Devices Ltd. All rights reserved. Privacy | Terms | Contact</footer>"
                "</body></html>")

    def pdf_text(self) -> str:
        """As text extracted from a PDF: lines wrapped at 60 characters with words hyphenated across lines, a header
        and a page number on every page, and the table flattened into space-aligned columns."""
        lines = [f"{self.product} user guide", f"Last updated: {self.updated}", ""]
        for title, body in self.sections():
            lines.append(title.upper())
            if body.startswith("|"):
                for row in body.splitlines():
                    if row.startswith("|---"):
                        continue
                    a, b = [c.strip() for c in row.strip("|").split("|")]
                    lines.append(f"{a:<20}{b}")
            else:
                for wrapped in textwrap.wrap(body, 60, break_long_words=False):
                    lines.append(wrapped)
            lines.append("")
        hyphenated = []
        for i, line in enumerate(lines):                       # break the last long word of some lines with a hyphen
            words = line.split(" ")
            if len(words) > 4 and len(words[-1]) > 7 and i % 3 == 0:
                cut = len(words[-1]) // 2
                hyphenated += [" ".join(words[:-1] + [words[-1][:cut] + "-"]), words[-1][cut:]]
            else:
                hyphenated.append(line)
        pages, out = [hyphenated[i:i + 14] for i in range(0, len(hyphenated), 14)], []
        for n, page in enumerate(pages, start=1):
            out += [f"Example Devices Ltd - {self.product}", ""] + page + ["", f"Page {n} of {len(pages)}", "\f"]
        return "\n".join(out)


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    answer: str | None            # None: the documents do not contain the answer
    kind: str                     # single | multi | compare | unanswerable
    support: tuple[tuple[str, str], ...]     # (guide id, section title) needed to answer


@dataclass
class DocSet:
    guides: dict[str, Guide]
    questions: list[Question]
    formats: dict[str, str] = field(default_factory=dict)    # guide id -> the format it is published in

    def raw(self, guide_id: str) -> str:
        """The guide as it arrives for ingestion, in its published format."""
        guide = self.guides[guide_id]
        return {"markdown": guide.markdown, "html": guide.html, "pdf": guide.pdf_text}[self.formats[guide_id]]()


def load_docset(n_products: int = 30, seed: int = 0) -> DocSet:
    rng = random.Random(seed)
    names = [f"{b} {k}" for b in BRANDS for k in KINDS]
    rng.shuffle(names)
    guides: dict[str, Guide] = {}
    for name in names[:n_products]:
        facts = {"battery": rng.randrange(6, 60), "charge_time": rng.choice([45, 60, 75, 90, 120, 150]),
                 "warranty": rng.choice([12, 18, 24, 36]), "reset": rng.randrange(5, 25),
                 "weight": rng.randrange(20, 900), "water": rng.choice(["IP54", "IP67", "IP68", "IPX4", "none"]),
                 "price": rng.randrange(49, 1200)}
        gid = name.lower().replace(" ", "-")
        guides[gid] = Guide(gid, name, f"{name[:2].upper()}-{rng.randrange(1000, 10000)}", facts, "",
                            rng.choice(ACCESSORIES), None, f"2026-{rng.randrange(1, 12):02d}-{rng.randrange(1, 28):02d}")
    ids = list(guides)
    rng.shuffle(ids)
    for i in range(0, len(ids) - 1, 2):                        # pairs of products share a charger
        a, b = guides[ids[i]], guides[ids[i + 1]]
        a.charger = b.charger = CHARGERS[(i // 2) % len(CHARGERS)] + f" Gen {i // 2 + 1}"
        a.charger_partner, b.charger_partner = b.product, a.product
    for g in guides.values():
        if not g.charger:
            g.charger = "QuickVolt Universal"
    formats = {gid: ("markdown", "html", "pdf")[i % 3] for i, gid in enumerate(sorted(guides))}

    questions: list[Question] = []

    def add(text: str, answer: str | None, kind: str, support: tuple) -> None:
        questions.append(Question(f"r{len(questions):04d}", text, answer, kind, support))

    by_name = {g.product: g for g in guides.values()}
    for g in guides.values():
        for attribute in rng.sample(list(ATTRIBUTES), 3):
            section, forms, answer_form = ATTRIBUTES[attribute]
            add(rng.choice(forms).format(p=g.product), answer_form.format(v=g.facts[attribute]), "single",
                ((g.id, section),))
        if g.charger_partner:
            partner = by_name[g.charger_partner]
            attribute = rng.choice(["battery", "warranty", "weight"])
            section, _, answer_form = ATTRIBUTES[attribute]
            noun = {"battery": "battery life", "warranty": "warranty", "weight": "weight"}[attribute]
            add(f"what is the {noun} of the product that uses the same charger as the {g.product}",
                answer_form.format(v=partner.facts[attribute]), "multi",
                ((g.id, "Compatibility"), (partner.id, section)))
    pairs = rng.sample(list(guides.values()), 20)
    for a, b in zip(pairs[::2], pairs[1::2]):
        heavier = a if a.facts["weight"] > b.facts["weight"] else b
        add(f"which is heavier, the {a.product} or the {b.product}", heavier.product, "compare",
            ((a.id, "Specifications"), (b.id, "Specifications")))
    for g in rng.sample(list(guides.values()), 12):
        add(rng.choice([f"what colours is the {g.product} available in", f"does the {g.product} support wireless charging",
                        f"what screen size does the {g.product} have"]), None, "unanswerable", ())
    rng.shuffle(questions)
    questions = [Question(f"r{i:04d}", q.text, q.answer, q.kind, q.support) for i, q in enumerate(questions)]
    return DocSet(guides, questions, formats)
