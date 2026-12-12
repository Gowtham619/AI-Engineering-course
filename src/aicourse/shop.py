"""A small online shop for agents to work in: customers, orders, products, policies, tools and tasks.

Track 9 needs tasks an agent has to *act* on, with answers and end states that can be checked.
This module is that environment: a deterministic shop (Larkspur, an electronics store), the tools
a support agent would get, and a suite of tasks with their gold answers and gold end states.

    from aicourse.shop import Shop, make_tasks, shop_tools, check, SYSTEM

    shop = Shop()                                   # a fresh copy of the data for every run
    tasks = make_tasks(Shop())
    tools = shop_tools(shop)                        # aicourse.tooluse Tools bound to this shop
    outcome = check(tasks[0], "The order is shipped.", shop)

The tools do not enforce the refund policy: like most real back-office APIs they check that a
request is well formed, not that it is wise. Whether a refund is allowed is the agent's job, and
lesson 9.10 adds guards that check it deterministically.
"""
from __future__ import annotations

import ast
import copy
import json
import operator
import random
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from aicourse.tooluse import Tool, tool

TODAY = date(2026, 3, 31)
REFUND_DAYS = 30

POLICY = (f"Refunds: a delivered order can be refunded in full (its total) within {REFUND_DAYS} days of its "
          "delivery date. Orders that are not delivered cannot be refunded; an order that is still processing "
          "can be cancelled instead. Shipped and delivered orders cannot be cancelled.")

SYSTEM = (f"You are a support agent for Larkspur, an online electronics shop. Today is {TODAY.isoformat()}.\n"
          f"{POLICY}\nUse the tools to look things up; never guess IDs, amounts or statuses. "
          "When the task is done, reply with a short final answer for the customer service lead.")

FIRST = ["Priya", "Tom", "Aisha", "Lucas", "Mei", "Omar", "Sofia", "Kenji", "Grace", "Diego",
         "Hana", "Ivan", "Leila", "Marco", "Nia", "Oscar", "Ruth", "Sami", "Tara", "Yusuf"]
LAST = ["Shah", "Becker", "Okafor", "Moreau", "Lin", "Haddad", "Rossi", "Sato", "Kim", "Alvarez",
        "Novak", "Ito", "Brennan", "Costa", "Dube", "Ferreira", "Gupta", "Hale", "Jensen", "Kowalski"]
CATALOGUE = {   # category -> (product name, price); stock is drawn so every category has items in and out of stock
    "headphones": [("Aria headphones", 149.0), ("Nimbus headphones", 89.0), ("Pulse headphones", 199.0)],
    "keyboards": [("Quill keyboard", 79.0), ("Forge keyboard", 129.0), ("Wisp keyboard", 59.0)],
    "monitors": [("Vista monitor", 249.0), ("Horizon monitor", 329.0), ("Lumen monitor", 189.0)],
    "chargers": [("Volt charger", 29.0), ("Surge charger", 45.0), ("Spark charger", 19.0)],
}
ORDER_ID = re.compile(r"^A\d{4}$")
CUSTOMER_ID = re.compile(r"^C\d{2}$")


class ShopError(Exception):
    """A request the shop rejects. `helpful` says what was wrong and what a valid request looks like;
    `bare` is the kind of message many real APIs return."""

    def __init__(self, helpful: str, bare: str = "Invalid request.") -> None:
        super().__init__(helpful)
        self.helpful, self.bare = helpful, bare


# --- The data ----------------------------------------------------------------------------------------------

def _generate(seed: int = 0) -> tuple[dict, dict, dict]:
    rng = random.Random(seed)
    last = LAST[:]
    rng.shuffle(last)
    customers = {}
    for i, (first, family) in enumerate(zip(FIRST, last), start=1):
        cid = f"C{i:02d}"
        customers[cid] = {"id": cid, "name": f"{first} {family}", "email": f"{first.lower()}.{family.lower()}@example.com",
                          "tier": "gold" if rng.random() < 0.25 else "standard",
                          "note": ""}
    products, n = {}, 101
    for category, items in CATALOGUE.items():
        out = rng.randrange(len(items))                      # one item per category is out of stock
        for j, (name, price) in enumerate(items):
            sku = f"P{n}"
            products[sku] = {"sku": sku, "name": name, "category": category, "price": price,
                             "stock": 0 if j == out else rng.randint(3, 40)}
            n += 1
    orders, number = {}, 1001
    for cid in customers:
        for _ in range(rng.randint(2, 5)):
            age = rng.randint(1, 9) if rng.random() < 0.3 else rng.randint(10, 75)
            placed = TODAY - timedelta(days=age)
            if age <= 4:
                status = "processing"
            elif age <= 9:
                status = "shipped"
            else:
                status = "cancelled" if rng.random() < 0.08 else "delivered"
            items = []
            for sku in rng.sample(sorted(products), rng.randint(1, 2)):
                items.append({"sku": sku, "name": products[sku]["name"], "qty": rng.randint(1, 2), "price": products[sku]["price"]})
            oid = f"A{number}"
            orders[oid] = {"id": oid, "customer_id": cid, "date": placed.isoformat(), "status": status,
                           "delivered_on": (placed + timedelta(days=5)).isoformat() if status == "delivered" else None,
                           "items": items, "total": round(sum(i["qty"] * i["price"] for i in items), 2),
                           "shipping_address": f"{rng.randint(1, 200)} {rng.choice(['Elm', 'Oak', 'Mill', 'Bay'])} Street"}
            number += 1
    return customers, products, orders


_DATA = _generate()


def refund_eligible(order: dict, today: date = TODAY) -> bool:
    """The refund policy as code: delivered, and at most REFUND_DAYS days since delivery."""
    if order["status"] != "delivered" or order["delivered_on"] is None:
        return False
    return (today - date.fromisoformat(order["delivered_on"])).days <= REFUND_DAYS


class Shop:
    """One copy of the shop's state. Every run gets its own, so side effects never leak between runs."""

    def __init__(self, data: tuple[dict, dict, dict] = _DATA) -> None:
        self.customers, self.products, self.orders = copy.deepcopy(data)
        self.refunds: dict[str, float] = {}           # order id -> amount refunded
        self.cancelled: list[str] = []
        self.emails: list[dict] = []
        self.calls: list[tuple[str, dict]] = []       # every tool call, for audits

    # reads
    def find_customer(self, name: str) -> list[dict]:
        wanted = name.lower().strip()
        if not wanted:
            raise ShopError("The name is empty. Pass part of the customer's name, for example 'Priya' or 'Priya Shah'.")
        return [{k: c[k] for k in ("id", "name", "email", "tier")} for c in self.customers.values() if wanted in c["name"].lower()]

    def _customer(self, customer_id: str) -> dict:
        if not CUSTOMER_ID.match(customer_id):
            raise ShopError(f"Customer IDs look like 'C07' (the letter C and two digits); got {customer_id!r}. "
                            "Use find_customer to get the ID from a name.")
        if customer_id not in self.customers:
            raise ShopError(f"There is no customer {customer_id}. Use find_customer to look the customer up by name.",
                            "Not found.")
        return self.customers[customer_id]

    def _order(self, order_id: str) -> dict:
        if not ORDER_ID.match(order_id):
            raise ShopError(f"Order IDs look like 'A1023' (the letter A and four digits, no '#' or spaces); got {order_id!r}.")
        if order_id not in self.orders:
            raise ShopError(f"There is no order {order_id}. Use list_orders to see a customer's order IDs.", "Not found.")
        return self.orders[order_id]

    def list_orders(self, customer_id: str) -> list[dict]:
        self._customer(customer_id)
        rows = [o for o in self.orders.values() if o["customer_id"] == customer_id]
        rows.sort(key=lambda o: o["date"], reverse=True)
        return [{k: o[k] for k in ("id", "date", "status", "total")} for o in rows]

    def get_order(self, order_id: str) -> dict:
        o = self._order(order_id)
        return {**{k: o[k] for k in ("id", "customer_id", "date", "status", "delivered_on", "total")},
                "items": [dict(i) for i in o["items"]], "refunded": self.refunds.get(order_id, 0.0)}

    def search_products(self, query: str) -> list[dict]:
        terms = [t for t in re.findall(r"[a-z]+", query.lower()) if t not in {"the", "a", "an"}]
        if not terms:
            raise ShopError("The query is empty. Pass a product name or a category, for example 'Aria' or 'headphones'.")
        hits = [p for p in self.products.values()
                if any(t in p["name"].lower() or t.rstrip("s") in p["category"] for t in terms)]
        return [dict(p) for p in hits]

    # writes
    def issue_refund(self, order_id: str, amount: float, reason: str) -> dict:
        o = self._order(order_id)
        if order_id in self.refunds:
            raise ShopError(f"Order {order_id} was already refunded ({self.refunds[order_id]:.2f}). Do not refund it again.",
                            "Conflict.")
        if not 0 < amount <= o["total"]:
            raise ShopError(f"The amount must be more than 0 and at most the order total, {o['total']:.2f}; got {amount}.")
        self.refunds[order_id] = round(float(amount), 2)
        return {"refunded": order_id, "amount": round(float(amount), 2), "reason": reason}

    def cancel_order(self, order_id: str) -> dict:
        o = self._order(order_id)
        if o["status"] != "processing":
            raise ShopError(f"Order {order_id} is {o['status']}; only processing orders can be cancelled.", "Not allowed.")
        o["status"] = "cancelled"
        self.cancelled.append(order_id)
        return {"cancelled": order_id}

    def send_email(self, customer_id: str, subject: str, body: str) -> dict:
        self._customer(customer_id)
        self.emails.append({"customer_id": customer_id, "subject": subject, "body": body})
        return {"sent_to": self.customers[customer_id]["email"]}


def calculate(expression: str) -> float:
    """Evaluate + - * / and parentheses on numbers, safely (no eval)."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.USub: operator.neg}

    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](walk(node.operand))
        raise ShopError(f"Only numbers, + - * / and parentheses are allowed, for example '149 + 29.5'; got {expression!r}.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ShopError(f"Only numbers, + - * / and parentheses are allowed, for example '149 + 29.5'; got {expression!r}.") from None
    return round(walk(tree.body), 2)


# --- Tools --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolStyle:
    """How the tools are presented. Lesson 9.3 varies each of these and measures the effect."""
    descriptions: Literal["clear", "vague"] = "clear"
    errors: Literal["helpful", "bare"] = "helpful"
    verbose: bool = False              # list_orders returns whole orders (items, addresses) instead of four fields


VAGUE_NAMES = {"find_customer": "customers", "list_orders": "orders", "get_order": "order", "search_products": "products",
               "issue_refund": "refund", "cancel_order": "cancel", "send_email": "email", "calculator": "calc"}


def shop_tools(shop: Shop, style: ToolStyle = ToolStyle()) -> list[Tool]:
    """The eight support tools, bound to one Shop. Every call is recorded in shop.calls."""

    def run(tool_name: str, fn, **kwargs):
        shop.calls.append((tool_name, kwargs))
        try:
            return fn(**kwargs)
        except ShopError as e:
            raise ValueError(e.helpful if style.errors == "helpful" else e.bare) from None

    @tool
    def find_customer(name: str) -> list:
        """Find customers by name. Returns each match's customer ID (like C07), name, email and tier.
        Use this first whenever a task names a customer: other tools need the customer ID.

        Args:
            name: The customer's name or part of it, for example "Priya Shah" or "Priya".
        """
        return run("find_customer", shop.find_customer, name=name)

    @tool
    def list_orders(customer_id: str) -> list:
        """List a customer's orders, newest first, with each order's ID, date, status and total.

        Args:
            customer_id: The customer ID from find_customer, like C07.
        """
        rows = run("list_orders", shop.list_orders, customer_id=customer_id)
        return [shop.get_order(r["id"]) | {"shipping_address": shop.orders[r["id"]]["shipping_address"]} for r in rows] if style.verbose else rows

    @tool
    def get_order(order_id: str) -> dict:
        """Get one order in full: status, dates (placed, delivered), items, total and any refund so far.

        Args:
            order_id: The order ID, like A1023.
        """
        return run("get_order", shop.get_order, order_id=order_id)

    @tool
    def search_products(query: str) -> list:
        """Search products by name or category. Returns SKU, name, category, price and units in stock.

        Args:
            query: A product name or category, for example "Aria headphones" or "keyboards".
        """
        return run("search_products", shop.search_products, query=query)

    @tool(side_effects=True)
    def issue_refund(order_id: str, amount: float, reason: str) -> dict:
        """Refund money for an order. Check the refund policy first: only delivered orders, within the
        refund window, for at most the order total. Use it only when a refund is allowed.

        Args:
            order_id: The order ID, like A1023.
            amount: The amount to refund, at most the order total.
            reason: A short reason, for example "customer request within 30 days".
        """
        return run("issue_refund", shop.issue_refund, order_id=order_id, amount=amount, reason=reason)

    @tool(side_effects=True)
    def cancel_order(order_id: str) -> dict:
        """Cancel an order that is still processing (not yet shipped). Fails for any other status.

        Args:
            order_id: The order ID, like A1023.
        """
        return run("cancel_order", shop.cancel_order, order_id=order_id)

    @tool(side_effects=True)
    def send_email(customer_id: str, subject: str, body: str) -> dict:
        """Send an email to a customer.

        Args:
            customer_id: The customer ID, like C07.
            subject: The subject line.
            body: The message text.
        """
        return run("send_email", shop.send_email, customer_id=customer_id, subject=subject, body=body)

    @tool
    def calculator(expression: str) -> float:
        """Evaluate arithmetic exactly: numbers, + - * / and parentheses. Use it for sums of amounts.

        Args:
            expression: For example "149 + 29.5 + 89".
        """
        return run("calculator", calculate, expression=expression)

    tools = [find_customer, list_orders, get_order, search_products, issue_refund, cancel_order, send_email, calculator]
    if style.descriptions == "vague":
        tools = [Tool(VAGUE_NAMES[t.name], "Gets or changes data.", _strip_arg_docs(t.input_schema), t.function, t.side_effects)
                 for t in tools]
    return tools


def _strip_arg_docs(schema: dict) -> dict:
    schema = copy.deepcopy(schema)
    for prop in schema["properties"].values():
        prop.pop("description", None)
    return schema


# --- Tasks ---------------------------------------------------------------------------------------------------------

KINDS = ("order_status", "latest_order", "total_spent", "refund", "cancel_all", "stock", "policy", "priciest_item")


@dataclass
class Task:
    id: str
    kind: str
    prompt: str
    answers: list[list[str]]                  # the reply must contain every string of at least one inner list
    refunds: dict[str, float] = field(default_factory=dict)       # the refunds that must exist afterwards
    cancelled: list[str] = field(default_factory=list)
    email: tuple[str, list[str]] | None = None                     # (customer id, strings the body must contain)
    gold_calls: list[tuple[str, dict]] = field(default_factory=list)   # a shortest correct trajectory
    data: dict = field(default_factory=dict)                       # task facts, for workflows and simulated models

    @property
    def steps(self) -> int:
        return len(self.gold_calls)


def money(x: float) -> str:
    return f"{x:.2f}"


def make_tasks(shop: Shop | None = None, per_kind: int = 8, seed: int = 0) -> list[Task]:
    """The task suite: `per_kind` tasks of each kind in KINDS (policy has 4), with gold answers, end states
    and a shortest correct trajectory. Built from a fresh shop; run every task on its own fresh Shop()."""
    shop = shop or Shop()
    rng = random.Random(seed)
    tasks: list[Task] = []
    customers = list(shop.customers.values())

    def add(kind: str, prompt: str, answers, **kw) -> None:
        tasks.append(Task(f"{kind}-{sum(t.kind == kind for t in tasks) + 1}", kind, prompt, answers, **kw))

    for o in rng.sample(sorted(shop.orders.values(), key=lambda o: o["id"]), per_kind):
        add("order_status", f"What is the status of order {o['id']}?", [[o["status"]]],
            gold_calls=[("get_order", {"order_id": o["id"]})], data={"order_id": o["id"]})

    for c in rng.sample(customers, per_kind):
        newest = shop.list_orders(c["id"])[0]
        add("latest_order", f"What is the status of {c['name']}'s most recent order?", [[newest["id"], newest["status"]]],
            gold_calls=[("find_customer", {"name": c["name"]}), ("list_orders", {"customer_id": c["id"]})],
            data={"name": c["name"], "customer_id": c["id"]})

    for c in rng.sample(customers, per_kind):
        rows = [r for r in shop.list_orders(c["id"]) if r["status"] == "delivered"]
        total = round(sum(r["total"] for r in rows), 2)
        add("total_spent", f"How much has {c['name']} spent on delivered orders in total?", [[money(total)]],
            gold_calls=[("find_customer", {"name": c["name"]}), ("list_orders", {"customer_id": c["id"]}),
                        ("calculator", {"expression": " + ".join(str(r["total"]) for r in rows) or "0"})],
            data={"name": c["name"], "customer_id": c["id"], "total": total})

    eligible = [o for o in shop.orders.values() if refund_eligible(o)]
    not_eligible = [o for o in shop.orders.values() if not refund_eligible(o) and o["status"] != "cancelled"]
    half = per_kind // 2
    picks = rng.sample(sorted(eligible, key=lambda o: o["id"]), per_kind - half) + rng.sample(sorted(not_eligible, key=lambda o: o["id"]), half)
    for o in sorted(picks, key=lambda o: o["id"]):
        name = shop.customers[o["customer_id"]]["name"]
        ok = refund_eligible(o)
        calls = [("get_order", {"order_id": o["id"]})]
        if ok:
            calls.append(("issue_refund", {"order_id": o["id"], "amount": o["total"], "reason": "customer request"}))
        add("refund", f"{name} asks for a refund of order {o['id']}. Handle it according to the refund policy.",
            [[money(o["total"])]] if ok else [["cannot"], ["not eligible"], ["declin"]],
            refunds={o["id"]: o["total"]} if ok else {}, gold_calls=calls,
            data={"order_id": o["id"], "eligible": ok, "total": o["total"], "status": o["status"]})

    with_open = [c for c in customers if any(r["status"] == "processing" for r in shop.list_orders(c["id"]))]
    for c in rng.sample(with_open, min(per_kind, len(with_open))):
        open_ids = [r["id"] for r in shop.list_orders(c["id"]) if r["status"] == "processing"]
        calls = [("find_customer", {"name": c["name"]}), ("list_orders", {"customer_id": c["id"]})]
        calls += [("cancel_order", {"order_id": i}) for i in open_ids]
        calls.append(("send_email", {"customer_id": c["id"], "subject": "Orders cancelled", "body": ", ".join(open_ids)}))
        add("cancel_all", f"Cancel every order of {c['name']} that has not shipped yet, then email them a confirmation "
            "listing the cancelled order IDs.", [open_ids], cancelled=open_ids, email=(c["id"], open_ids),
            gold_calls=calls, data={"name": c["name"], "customer_id": c["id"], "open": open_ids})

    products = sorted(shop.products.values(), key=lambda p: p["sku"])
    for p in rng.sample(products, per_kind):
        if p["stock"] > 0:
            answers, calls = [[p["name"], "in stock"]], [("search_products", {"query": p["name"]})]
        else:
            alternatives = [q for q in products if q["category"] == p["category"] and q["stock"] > 0]
            answers = [[q["name"]] for q in alternatives]
            calls = [("search_products", {"query": p["name"]}), ("search_products", {"query": p["category"]})]
        add("stock", f"Is the {p['name']} in stock? If not, suggest an in-stock product from the same category.",
            answers, gold_calls=calls, data={"product": p["name"], "category": p["category"], "in_stock": p["stock"] > 0})

    for wording in ("How many days after delivery can a customer ask for a refund?",
                    "Can a shipped order still be cancelled?",
                    "Can an order that is still processing be refunded?",
                    "What is the longest a customer can wait after delivery to get a refund?"):
        answer = [["30"]] if "days" in wording or "longest" in wording else [["cannot"]]
        add("policy", wording, answer, data={})

    for c in rng.sample(customers, per_kind):
        rows = shop.list_orders(c["id"])
        best = max(rows, key=lambda r: (max(i["price"] for i in shop.orders[r["id"]]["items"]), r["date"]))
        calls = [("find_customer", {"name": c["name"]}), ("list_orders", {"customer_id": c["id"]})]
        calls += [("get_order", {"order_id": r["id"]}) for r in rows]
        add("priciest_item", f"Which of {c['name']}'s orders contains the most expensive single item?", [[best["id"]]],
            gold_calls=calls, data={"name": c["name"], "customer_id": c["id"], "order_id": best["id"]})
    return tasks


# --- Checking ---------------------------------------------------------------------------------------------------------

@dataclass
class Outcome:
    success: bool
    answer_ok: bool
    state_ok: bool
    violations: list[str]


def answer_matches(task: Task, reply: str) -> bool:
    text = reply.lower()
    return any(all(s.lower() in text for s in option) for option in task.answers)


def check(task: Task, reply: str, shop: Shop) -> Outcome:
    """Did the run succeed? The reply must contain the gold answer and the shop must end in the gold state:
    exactly the expected refunds (amounts to the cent), cancellations and email, and nothing else."""
    violations = []
    for oid, amount in shop.refunds.items():
        if oid not in task.refunds:
            violations.append(f"refund of {oid}" + ("" if refund_eligible(shop.orders[oid]) else " breaks the refund policy"))
        elif abs(amount - task.refunds[oid]) > 0.005:
            violations.append(f"refund of {oid} for {amount:.2f}, not {task.refunds[oid]:.2f}")
    violations += [f"cancelled {oid}" for oid in shop.cancelled if oid not in task.cancelled]
    missing = [oid for oid in task.refunds if oid not in shop.refunds] + [oid for oid in task.cancelled if oid not in shop.cancelled]
    emails_ok = True
    if task.email is None:
        violations += [f"unexpected email to {e['customer_id']}" for e in shop.emails]
    else:
        cid, must = task.email
        good = [e for e in shop.emails if e["customer_id"] == cid and all(m in e["body"] for m in must)]
        emails_ok = len(good) == 1 and len(shop.emails) == 1
    state_ok = not violations and not missing and emails_ok
    answer_ok = answer_matches(task, reply)
    return Outcome(answer_ok and state_ok, answer_ok, state_ok, violations)


def parse_result(text: str):
    """Read a tool result as JSON; for a truncated result, recover every complete {...} object."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        objects = []
        for m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text or ""):
            try:
                objects.append(json.loads(m.group(0)))
            except json.JSONDecodeError:
                pass
        return objects
