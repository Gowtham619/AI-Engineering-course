"""Generated customer-support tickets with known answers, for prompt-engineering lessons.

Each ticket has a category, an urgency and, sometimes, an order ID. Some
tickets are deliberately ambiguous: they mention cues from two categories,
and a written rule decides which one is correct. Those are the cases where
prompt wording matters.

    from aicourse.tickets import generate_tickets
    tickets = generate_tickets(200)
    tickets[0].text, tickets[0].category
"""
from __future__ import annotations

import random
from dataclasses import dataclass

CATEGORIES = ["billing", "technical", "account", "shipping", "refund"]

# The rule an expert would write down. Lessons put these in prompts.
DEFINITIONS = {
    "billing": "a question or problem about a charge, invoice or payment, when no money back is requested",
    "technical": "the product or app misbehaves: crashes, errors, features not working",
    "account": "signing in, passwords, email address or profile settings, even when an error message is shown",
    "shipping": "where an order is, when it arrives, or the delivery address, when no money back is requested",
    "refund": "the customer asks for their money back, whatever the cause",
}

# Words that suggest each category. The simulated model reads these too.
CUES = {
    "billing": ["charged", "invoice", "payment", "card", "bill"],
    "technical": ["crashes", "error", "bug", "freezes", "broken"],
    "account": ["password", "log in", "sign in", "email address", "username"],
    "shipping": ["package", "delivery", "tracking", "arrived", "courier"],
    "refund": ["refund", "money back", "reimburse", "return it"],
}

NAMES = ["Priya", "Tom", "Aisha", "Lucas", "Mei", "Omar", "Sofia", "Kenji", "Grace", "Diego"]
URGENT = ["please fix this today", "I need this sorted immediately", "this is urgent", "asap please"]
CALM = ["no rush", "whenever you get a chance", "thanks in advance", "appreciate your help"]

CLEAR = {
    "billing": ["I was charged twice for my subscription this month.",
                "My invoice shows a payment I don't recognise.",
                "My card payment failed but the bill still says due."],
    "technical": ["The app crashes every time I open the settings page.",
                  "I get an error 500 when I upload a photo.",
                  "The editor freezes after a few minutes and I lose my work."],
    "account": ["I forgot my password and the reset link never comes.",
                "I want to change the email address on my profile.",
                "I can't sign in even though my username is correct."],
    "shipping": ["My package was due on Monday and tracking hasn't moved.",
                 "Can I change the delivery address for my order?",
                 "The courier says it arrived but nothing is at my door."],
    "refund": ["I'd like a refund for the plan I cancelled.",
               "Please give me my money back for the duplicate order.",
               "I want to return it and get reimbursed."],
}

# (correct category, other category it looks like, text). The correct label follows DEFINITIONS.
AMBIGUOUS = [
    ("refund", "billing", "I was charged twice and I want my money back for the second charge."),
    ("refund", "shipping", "My package never arrived, so I'd like a refund please."),
    ("account", "technical", "I get an error message every time I try to log in."),
    ("billing", "refund", "Why was I charged more than last month? I'm not asking for a refund, just an explanation."),
    ("shipping", "refund", "The delivery is late again; I don't want a refund, I just need to know where it is."),
    ("account", "technical", "The password reset page shows an error and won't let me sign in."),
]


@dataclass(frozen=True)
class Ticket:
    id: str
    text: str
    category: str
    urgency: str                    # "high" or "low"
    order_id: str | None
    ambiguous: bool
    looks_like: str | None = None   # for ambiguous tickets, the tempting wrong category


def generate_tickets(n: int, seed: int = 0, ambiguous_share: float = 0.3) -> list[Ticket]:
    rng = random.Random(seed)
    tickets = []
    for i in range(n):
        if rng.random() < ambiguous_share:
            category, looks_like, body = rng.choice(AMBIGUOUS)
            ambiguous = True
        else:
            category = rng.choice(CATEGORIES)
            body, looks_like, ambiguous = rng.choice(CLEAR[category]), None, False
        order_id = f"A{rng.randrange(1000, 9999)}" if rng.random() < 0.6 else None
        urgent = rng.random() < 0.35
        parts = [f"Hi, this is {rng.choice(NAMES)}.", body]
        if order_id:
            parts.append(f"My order number is {order_id}.")
        parts.append((rng.choice(URGENT) if urgent else rng.choice(CALM)).capitalize() + ".")
        tickets.append(Ticket(f"t{i:04d}", " ".join(parts), category, "high" if urgent else "low",
                              order_id, ambiguous, looks_like))
    return tickets
