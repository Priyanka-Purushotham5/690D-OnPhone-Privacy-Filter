from __future__ import annotations

import copy
import random
import re

from pf.schema import Screen, SyntheticSpan

testCards = ["4111111111111111", "5555555555554444", "4012888888881881", "378282246310005"]
medical = ["biopsy results", "insulin refill", "MRI appointment", "therapy session",
           "blood test results", "allergy prescription", "cardiology follow-up"]
typeToClass = {
    "PERSON": "IDENTIFIER", "PHONE": "IDENTIFIER", "EMAIL": "IDENTIFIER",
    "ADDRESS": "IDENTIFIER", "ZIP": "IDENTIFIER", "DATE": "IDENTIFIER", "OTP": "IDENTIFIER",
    "CARD": "FINANCIAL", "ACCOUNT": "FINANCIAL", "BALANCE": "FINANCIAL",
    "MEDICAL": "HEALTH", "MESSAGE": "SOCIAL",
}
slotRules = [
    (r"e-?mail", "EMAIL"), (r"phone|mobile|tel", "PHONE"),
    (r"birth|dob", "DATE"), (r"zip|postal", "ZIP"), (r"card", "CARD"), (r"balance|amount", "BALANCE"),
    (r"account|iban|routing", "ACCOUNT"), (r"street|address|addr", "ADDRESS"),
    (r"full.?name|first.?name|last.?name|^name$|contact.?name|sender|title_name", "PERSON"),
    (r"snippet|preview|message|body", "MESSAGE"), (r"otp|code", "OTP"),
]


def _Faker(seed: int):
    from faker import Faker
    f = Faker("en_US")
    f.seed_instance(seed)
    return f


def Phone(rng: random.Random) -> tuple[str, str]:
    area = rng.randint(201, 989)
    line = rng.randint(100, 199)
    fmts = {
        "e164": f"+1{area}555{line:04d}",
        "intl_dash": f"+1 {area}-555-{line:04d}",
        "paren": f"({area}) 555-{line:04d}",
        "dots": f"{area}.555.{line:04d}",
    }
    k = rng.choice(list(fmts))
    return fmts[k], k


def Card(rng: random.Random) -> tuple[str, str]:
    n = rng.choice(testCards)
    k = rng.choice(["plain", "grouped", "masked"])
    if k == "grouped":
        return " ".join(n[i:i + 4] for i in range(0, len(n), 4)), k
    if k == "masked":
        return f"•••• {n[-4:]}", k
    return n, k


def Balance(rng: random.Random) -> tuple[str, str]:
    v = rng.uniform(5, 25000)
    k = rng.choice(["dollar", "label", "plain"])
    s = f"${v:,.2f}"
    return ({"dollar": s, "label": f"Balance: {s}", "plain": f"{v:.2f} USD"}[k]), k


def Date(rng: random.Random) -> tuple[str, str]:
    y, m, d = rng.randint(1955, 2005), rng.randint(1, 12), rng.randint(1, 28)
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m - 1]
    fmts = {"us": f"{m:02d}/{d:02d}/{y}", "long": f"{mon} {d}, {y}", "iso": f"{y}-{m:02d}-{d:02d}"}
    k = rng.choice(list(fmts))
    return fmts[k], k


def MakeValue(vtype: str, rng: random.Random, fk) -> tuple[str, str]:
    if vtype == "PHONE":
        return Phone(rng)
    if vtype == "CARD":
        return Card(rng)
    if vtype == "BALANCE":
        return Balance(rng)
    if vtype == "DATE":
        return Date(rng)
    if vtype == "PERSON":
        return fk.name(), "plain"
    if vtype == "EMAIL":
        return fk.free_email(), "plain"
    if vtype == "ZIP":
        return f"{rng.randint(1001, 99950):05d}", "plain"
    if vtype == "ADDRESS":
        return fk.street_address(), "plain"
    if vtype == "ACCOUNT":
        return f"****{rng.randint(1000, 9999)}", "masked"
    if vtype == "OTP":
        return f"Your code is {rng.randint(100000, 999999)}", "sentence"
    if vtype == "MEDICAL":
        return f"Your {rng.choice(medical)} are ready", "sentence"
    if vtype == "MESSAGE":
        templ = rng.choice([
            "Call me at {phone} when you land",
            "Can you send the rent to {name}?",
            "My new address is {addr}",
            "Reminder: {med} tomorrow at 9",
        ])
        return templ.format(phone=Phone(rng)[0], name=fk.first_name(),
                            addr=fk.street_address(), med=rng.choice(medical)), "sentence"
    raise ValueError(vtype)


def SlotType(screen: Screen, idx: int) -> str | None:
    item = screen.Item(idx)
    keys = [item.resourceId.lower(), item.hint.lower()]
    pos = next(i for i, it in enumerate(screen.items) if it.idx == idx)
    if item.editable and pos > 0 and not screen.items[pos - 1].editable:
        keys.append(screen.items[pos - 1].VisibleText().lower())
    for key in keys:
        if not key:
            continue
        for pat, vtype in slotRules:
            if re.search(pat, key):
                return vtype
    return None


def InjectPii(screen: Screen, rng: random.Random, variants: int = 2,
               seed: int = 0) -> list[Screen]:
    out = []
    for v in range(variants):
        fk = _Faker(seed * 1000 + v)
        s = copy.deepcopy(screen)
        s.screenId = f"{screen.screenId}_v{v}"
        s.syntheticSpans = []
        for it in s.items:
            if it.isPassword:
                continue
            vtype = SlotType(s, it.idx)
            if vtype is None:
                continue
            value, fmt = MakeValue(vtype, rng, fk)
            it.text = value
            s.syntheticSpans.append(SyntheticSpan(idx=it.idx, type=vtype, value=value, format=fmt))
        out.append(s)
    return out
