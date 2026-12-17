#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Calibration samples for d1-Omni-2B and d1-2B: synthetic decision requests packed as d1 serves them.

    data = CalibData(ref, nsamples=128, seqlen=2048, seed=42)   # ref: d1_ref.reader(package)(snapshot, dtype)
    for sample in data: model(**sample)                         # model.py's D1Calib

No dataset is read: every request is generated here from `seed` - a state (JSON: a support ticket, an order, a
CRM lead, sensor readings, an invoice; or text: a service log, an e-mail thread, meeting notes) and 1 to 16
questions on it of every type d1 reads (noul, choice with up to 26 and with more than 26 options, a multiple
choice, score, text / number / date reads, a number estimate on a grid). Each request goes through d1's own prompt
and packing (`SystemOne._sequences`: `prompt.prefix_text` / `suffix_layout`, `attention.pack_set` under `set`), so a
sample is exactly what the engine's pass reads: `[state][q1]..[qn]` with each token's question index (-1 on the
state) for the `set` mask of the full layers.

Lengths: each sample's state grows item by item to a target drawn uniformly from [min(192, seqlen / 2), seqlen]
tokens (the packed sequence, questions included); questions are dropped from the end when the packed sequence would
pass `seqlen`. Every sample is right-padded to `seqlen` (AutoRound's rows are one length): `attention_mask` 0 on the
padding (out of the loss), the padding's question -1, as d1_ref's batches pad.

`sha256()` hashes every sample's ids, question indices and state length in order: the export header records it.
"""
from __future__ import annotations

import copy
import hashlib
import random

import torch

FIRST = ["Anna", "Ben", "Chen", "Dana", "Emil", "Fatima", "Goran", "Hana", "Ivan", "Julia", "Kofi", "Lena", "Marco",
         "Nora", "Omar", "Priya", "Quentin", "Rosa", "Sven", "Tomasz", "Uma", "Victor", "Wei", "Yara", "Zoe"]
LAST = ["Schmidt", "Nowak", "Garcia", "Kim", "Okafor", "Rossi", "Jensen", "Dubois", "Silva", "Tanaka", "Weber",
        "Kowalski", "Haddad", "Larsen", "Moreau", "Petrov", "Singh", "Novak", "Fischer", "Lopez"]
CITIES = [("Leipzig", "Germany"), ("Dresden", "Germany"), ("Lyon", "France"), ("Porto", "Portugal"),
          ("Gdansk", "Poland"), ("Brno", "Czechia"), ("Graz", "Austria"), ("Malmo", "Sweden"), ("Turin", "Italy"),
          ("Ghent", "Belgium"), ("Utrecht", "Netherlands"), ("Cork", "Ireland"), ("Bilbao", "Spain"),
          ("Tampere", "Finland"), ("Aarhus", "Denmark"), ("Basel", "Switzerland"), ("Cluj", "Romania"),
          ("Riga", "Latvia"), ("Austin", "United States"), ("Calgary", "Canada"), ("Osaka", "Japan"),
          ("Pune", "India"), ("Curitiba", "Brazil"), ("Perth", "Australia")]
COUNTRIES = sorted({c for _, c in CITIES} | {"Norway", "Greece", "Hungary", "Slovakia", "Slovenia", "Croatia",
                                              "Estonia", "Lithuania", "Mexico", "Chile", "South Korea",
                                              "New Zealand"})
LANGUAGES = ["English", "German", "French", "Spanish", "Portuguese", "Italian", "Dutch", "Polish", "Czech",
             "Swedish", "Danish", "Finnish", "Norwegian", "Greek", "Hungarian", "Romanian", "Bulgarian", "Croatian",
             "Slovak", "Slovenian", "Estonian", "Latvian", "Lithuanian", "Turkish", "Japanese", "Korean", "Chinese",
             "Hindi", "Arabic", "Hebrew"]
PRODUCTS = [("kettle", 39.90), ("desk lamp", 24.50), ("office chair", 189.00), ("USB-C hub", 32.99),
            ("monitor arm", 74.00), ("backpack", 59.95), ("water filter", 18.40), ("headphones", 129.00),
            ("coffee grinder", 64.90), ("bike light", 21.00), ("standing mat", 45.00), ("router", 99.00),
            ("printer toner", 54.30), ("keyboard", 69.90), ("webcam", 49.00), ("power bank", 29.99)]
CATEGORIES = ["kitchen", "lighting", "furniture", "computer accessories", "displays", "bags", "household",
              "audio", "outdoor", "networking", "printing", "input devices", "cameras", "batteries", "garden",
              "tools", "toys", "books", "music", "sports", "health", "beauty", "pets", "baby", "automotive",
              "groceries", "stationery", "software"]
SERVICES = ["nginx", "postgres", "redis", "auth-api", "billing-worker", "search", "cdn-edge", "kafka", "scheduler"]
EVENTS = ["upstream timed out after 30s", "connection reset by peer", "disk usage at {p}%", "slow query took {ms} ms",
          "retrying job {id} (attempt {n})", "certificate expires in {n} days", "health check failed", "OOM killed",
          "replica lag {ms} ms", "rate limit exceeded for client {id}", "deploy {id} finished", "config reloaded"]
LEVELS = ["INFO", "INFO", "INFO", "WARN", "WARN", "ERROR", "DEBUG"]
TICKET_LINES = [
    "My order {order} still shows as processing even though I paid on {date}.",
    "The parcel was scanned in {city} twice and then nothing happened for {n} days.",
    "I was charged {amount} EUR twice for the same subscription this month.",
    "Can you change the delivery address to {street} {n}, {city}?",
    "The {product} arrived with a cracked housing, I attach two photos.",
    "Please cancel the order, I found it cheaper elsewhere.",
    "I would like a refund of {amount} EUR to my original payment method.",
    "Thanks, the replacement works fine now.",
    "I cannot log in since the password reset, the code never arrives.",
    "This is the third time I write about this, nobody answers.",
    "Is there a warranty on the {product}? It stopped working after {n} weeks.",
    "We offered a voucher of {small} euros for the delay.",
    "The invoice {invoice} lists the wrong VAT number.",
    "Our team of {n} people needs the business plan from {date} on.",
]
NOTE_LINES = [
    "{name} will send the revised budget by {date}.",
    "The migration to the new {service} cluster is postponed by {n} weeks.",
    "We agreed to cap the pilot at {n} users and review it on {date}.",
    "Open question: who owns the {product} supplier contract after {date}?",
    "Costs so far are {amount} EUR, about {p}% of the plan.",
    "{name} raised a concern about the on-call load ({n} pages last week).",
    "Decision: ship the {service} fix behind a flag first.",
    "The customer in {city} asked for a discount of {p}% on the renewal.",
]
MAIL_LINES = [
    "Hi {name},\n\nfollowing up on our call: the quote for {n} units of the {product} is {amount} EUR excluding VAT.",
    "Could you confirm the delivery date? We need the goods in {city} before {date}.",
    "Unfortunately the shipment from {date} was incomplete, {n} units are missing.",
    "Please find the signed contract attached. The first payment of {amount} EUR is due on {date}.",
    "We would like to extend the trial by {n} days before deciding.",
    "Our accounting team asks for a corrected invoice ({invoice}).",
    "Best regards,\n{name} {last}",
    "I am out of office until {date}; for urgent matters call +49 341 {phone}.",
]


def _date(rng: random.Random, year: int = 2026) -> str:
    return f"{year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"


def _fill(rng: random.Random, line: str) -> str:
    city, _ = rng.choice(CITIES)
    product, price = rng.choice(PRODUCTS)
    return line.format(
        order=f"A-{rng.randint(10000, 99999)}", date=_date(rng), city=city, n=rng.randint(2, 40),
        amount=f"{rng.uniform(5, 2500):.2f}", street=rng.choice(["Hauptstrasse", "Rue Victor Hugo", "Via Roma",
                                                                   "Kungsgatan", "Main Street"]),
        product=product, small=rng.choice([5, 10, 15, 20, 25]), invoice=f"INV-{rng.randint(1000, 9999)}",
        name=rng.choice(FIRST), last=rng.choice(LAST), service=rng.choice(SERVICES), p=rng.randint(3, 97),
        phone=rng.randint(100000, 999999), price=price)


def _person(rng: random.Random) -> dict:
    first, last = rng.choice(FIRST), rng.choice(LAST)
    return {"name": f"{first} {last}", "email": f"{first.lower()}.{last.lower()}@example.com"}


# A domain: (make the state's fixed part, add one item to the state, the domain's questions). States are JSON objects
# (dicts) or text (str); `grow` returns the state with one more item.
def _ticket(rng):
    city, country = rng.choice(CITIES)
    return {"ticket_id": f"T-{rng.randint(100000, 999999)}", "created": _date(rng),
            "customer": {**_person(rng), "tier": rng.choice(["free", "plus", "business"]), "city": city,
                         "country": country},
            "channel": rng.choice(["email", "chat", "phone", "web form"]), "messages": []}


def _ticket_grow(rng, s):
    who = rng.choice(["customer", "customer", "agent"])
    s["messages"].append({"from": who, "at": f"{_date(rng)}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
                          "text": " ".join(_fill(rng, rng.choice(TICKET_LINES)) for _ in range(rng.randint(1, 3)))})
    return s


def _order(rng):
    city, country = rng.choice(CITIES)
    return {"order_id": f"A-{rng.randint(10000, 99999)}", "placed": _date(rng), "customer": _person(rng),
            "shipping": {"city": city, "country": country, "method": rng.choice(["standard", "express", "pickup"])},
            "currency": "EUR", "items": [], "events": []}


def _order_grow(rng, s):
    if rng.random() < 0.5:
        product, price = rng.choice(PRODUCTS)
        s["items"].append({"sku": f"SKU-{rng.randint(1000, 9999)}", "name": product, "qty": rng.randint(1, 6),
                           "unit_price": price, "category": rng.choice(CATEGORIES)})
    else:
        s["events"].append({"at": _date(rng), "status": rng.choice(["paid", "packed", "shipped", "in transit",
                                                                   "delayed", "delivered", "returned"]),
                            "note": _fill(rng, rng.choice(TICKET_LINES))})
    return s


def _lead(rng):
    city, country = rng.choice(CITIES)
    return {"lead": _person(rng), "company": f"{rng.choice(LAST)} {rng.choice(['GmbH', 'SAS', 'Ltd', 'AB', 'Inc'])}",
            "employees": rng.choice([8, 35, 120, 450, 2300]), "city": city, "country": country,
            "stage": rng.choice(["new", "contacted", "demo", "proposal", "negotiation"]), "notes": []}


def _lead_grow(rng, s):
    s["notes"].append({"date": _date(rng), "by": rng.choice(FIRST), "text": _fill(rng, rng.choice(NOTE_LINES))})
    return s


def _sensor(rng):
    city, _ = rng.choice(CITIES)
    return {"device": f"th-{rng.randint(100, 999)}", "site": f"{city} warehouse {rng.randint(1, 9)}",
            "firmware": f"{rng.randint(1, 4)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}", "readings": [], "alerts": []}


def _sensor_grow(rng, s):
    if rng.random() < 0.85:
        s["readings"].append({"t": f"{_date(rng)}T{rng.randint(0, 23):02d}:{rng.choice(['00', '15', '30', '45'])}",
                              "temp_c": round(rng.gauss(6, 4), 1), "humidity": rng.randint(30, 95),
                              "battery": rng.randint(5, 100)})
    else:
        s["alerts"].append({"t": _date(rng), "kind": rng.choice(["temperature high", "door open", "battery low",
                                                                "offline"]), "ack": rng.random() < 0.5})
    return s


def _invoice(rng):
    vendor = f"{rng.choice(LAST)} {rng.choice(['GmbH', 'SARL', 'Ltd', 'S.p.A.'])}"
    return {"invoice_no": f"INV-{rng.randint(1000, 9999)}", "issued": _date(rng), "due": _date(rng),
            "vendor": vendor, "vat_id": f"DE{rng.randint(100000000, 999999999)}", "currency": "EUR", "lines": []}


def _invoice_grow(rng, s):
    product, price = rng.choice(PRODUCTS)
    s["lines"].append({"description": f"{product} ({rng.choice(CATEGORIES)})", "qty": rng.randint(1, 50),
                       "unit_price": price, "vat_rate": rng.choice([0.07, 0.19, 0.2, 0.21])})
    return s


def _log(rng):
    return f"service log, host app-{rng.randint(1, 40)}, {_date(rng)}\n"


def _log_grow(rng, s):
    ev = rng.choice(EVENTS).format(p=rng.randint(60, 99), ms=rng.randint(80, 9000), id=rng.randint(1000, 99999),
                                   n=rng.randint(1, 9))
    return s + (f"{_date(rng)}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}Z "
                f"{rng.choice(LEVELS)} {rng.choice(SERVICES)}[{rng.randint(100, 9999)}]: {ev}\n")


def _mail(rng):
    return f"Subject: {rng.choice(['Quote', 'Delivery', 'Invoice', 'Contract', 'Re: order'])} {rng.randint(10, 999)}\n"


def _mail_grow(rng, s):
    return s + "\n" + _fill(rng, rng.choice(MAIL_LINES)) + "\n"


def _notes(rng):
    return f"Meeting notes {_date(rng)}, attendees: {', '.join(rng.sample(FIRST, rng.randint(2, 6)))}\n"


def _notes_grow(rng, s):
    return s + "- " + _fill(rng, rng.choice(NOTE_LINES)) + "\n"


def _questions(rng) -> list[dict]:
    """The question pool of a request (any state): the types d1 reads, phrased for the domains above."""
    pick = rng.sample
    return [
        {"type": "noul", "instructions": "Does the sender ask for a refund?"},
        {"type": "noul", "instructions": "Is a deadline or due date mentioned?"},
        {"type": "noul", "instructions": "Is anything reported as broken, failed or missing?",
         "criteria": {"true": "a fault, failure or missing item is reported", "false": "nothing is reported"}},
        {"type": "noul", "instructions": "Does this need a reply from us today?"},
        {"type": "choice", "instructions": "What is this mainly about?",
         "criteria": {"billing": "charges, invoices, refunds", "shipping": "delivery and parcels",
                      "account": "login and access", "product": "a product's function or defect",
                      "operations": "systems, services, devices", "sales": "offers, leads, contracts"}},
        {"type": "choice", "instructions": "Which country is involved?", "criteria": {c: c for c in COUNTRIES}},
        {"type": "choice", "instructions": "Which product category fits best?",
         "criteria": {c: f"goods in {c}" for c in pick(CATEGORIES, rng.randint(27, len(CATEGORIES)))}},
        {"type": "choice", "instructions": "Which language is the text written in?",
         "criteria": {lang: lang for lang in LANGUAGES}},
        {"type": "choice", "multiple": True, "instructions": "Which of these apply?",
         "criteria": {"payment": "money is mentioned", "delay": "something is late", "complaint": "a complaint",
                      "thanks": "someone says thanks"}},
        {"type": "score", "instructions": "How urgent is it?", "criteria": ["Can wait", "This week", "Today", "Now"]},
        {"type": "score", "instructions": "How negative is the tone?",
         "criteria": ["Friendly", "Neutral", "Annoyed", "Angry", "Furious"]},
        {"type": "score", "instructions": "How severe is the worst problem?", "criteria": ["None", "Minor", "Major"]},
        {"type": "text", "instructions": "What is the order, ticket or invoice number?"},
        {"type": "text", "instructions": "Who wrote it (name)?"},
        {"type": "text", "instructions": "Which city is mentioned first?"},
        {"type": "number", "instructions": "What amount of money is mentioned first?", "unit": "EUR"},
        {"type": "number", "instructions": "How many units or items are mentioned in total?"},
        {"type": "date", "instructions": "What is the earliest date mentioned?"},
        {"type": "date", "instructions": "By when is something due?"},
        {"type": "number", "instructions": "How many separate entries does it have?", "range": [0, 20], "step": 1},
        {"type": "number", "instructions": "What share of the entries report a problem, in percent?",
         "range": [0, 100], "step": 10},
    ]


DOMAINS = [(_ticket, _ticket_grow), (_order, _order_grow), (_lead, _lead_grow), (_sensor, _sensor_grow),
           (_invoice, _invoice_grow), (_log, _log_grow), (_mail, _mail_grow), (_notes, _notes_grow)]


class CalibData:
    """AutoRound's `dataset`: an iterable of sample dicts (D1Calib.forward's keyword arguments, batch 1), built
    once at construction (a list would be read as raw text samples)."""

    def __init__(self, ref, nsamples: int, seqlen: int, seed: int):
        self.seqlen, self.seed = seqlen, seed
        self.pad = ref.text.c.pad_token_id
        self.set_size = ref.set_size
        rng = random.Random(seed)
        self.samples, self.meta = [], []
        lo = min(192, seqlen // 2)
        for i in range(nsamples):
            seq, kind, items = self._one(ref, rng, rng.randint(lo, seqlen))
            self.samples.append(seq)
            self.meta.append({"domain": kind, "items": items, "length": len(seq[0]), "questions": max(seq[1])})

    def _one(self, ref, rng, target):
        """One request: questions dropped from the end until the bare state and its questions fit `seqlen` (a
        request whose first question alone does not fit is drawn again), then the state grown to `target`."""

        def packed(s, q):
            seqs = ref._sequences([(s, [ref.ask(x) for x in q], [])])
            assert len(seqs) == 1, "more questions than one set holds"
            _, _, ids, state_len, question, _, _ = seqs[0]
            return ids, list(question), state_len

        for _ in range(100):
            make, grow = rng.choice(DOMAINS)
            qs = rng.sample(_questions(rng), rng.randint(1, self.set_size))
            state = make(rng)
            cur = packed(state, qs)
            while len(cur[0]) > self.seqlen and len(qs) > 1:
                qs = qs[:-1]
                cur = packed(state, qs)
            if len(cur[0]) <= self.seqlen:
                break
        else:
            raise ValueError(f"seqlen {self.seqlen}: 100 requests drawn, none fits with one question")
        items = 0
        while len(cur[0]) < target:
            grown = grow(rng, copy.deepcopy(state))
            nxt = packed(grown, qs)
            if len(nxt[0]) > self.seqlen:
                break
            state, cur = grown, nxt
            items += 1
        return cur, make.__name__.strip("_"), items

    def __len__(self):
        return len(self.samples)

    def __iter__(self):
        for ids, question, state_len in self.samples:
            n, pad = len(ids), self.seqlen - len(ids)
            yield {"input_ids": torch.tensor([ids + [self.pad] * pad]),
                   "attention_mask": torch.tensor([[1] * n + [0] * pad]),
                   "state": torch.tensor([state_len]),
                   "question": torch.tensor([list(question) + [-1] * pad])}

    def sha256(self) -> str:
        h = hashlib.sha256()
        for ids, question, state_len in self.samples:
            for v in (ids, question, [state_len]):
                h.update(torch.tensor(list(v), dtype=torch.int32).numpy().tobytes())
                h.update(b"|")
        return h.hexdigest()

    def summary(self) -> dict:
        lengths = [m["length"] for m in self.meta]
        domains = {}
        for m in self.meta:
            domains[m["domain"]] = domains.get(m["domain"], 0) + 1
        return {"source": "synthetic (tools/quantize/d1/calib.py)", "seed": self.seed, "samples": len(self.samples),
                "seqlen": self.seqlen, "tokens": sum(lengths), "min_length": min(lengths),
                "max_length": max(lengths), "questions": sum(m["questions"] for m in self.meta),
                "domains": domains, "sha256": self.sha256()}
