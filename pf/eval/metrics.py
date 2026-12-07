from __future__ import annotations

import random
from dataclasses import dataclass

from pf.schema import Screen


@dataclass
class Counts:
    g: int = 0; gMissed: int = 0
    gCtx: int = 0; gCtxMissed: int = 0
    gExp: int = 0; gExpMissed: int = 0
    n: int = 0; nRedacted: int = 0
    tp: int = 0; fp: int = 0; fn: int = 0

    def Add(self, other: "Counts") -> "Counts":
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))
        return self


def ScreenCounts(screen: Screen, redacted: set[int]) -> Counts:
    c = Counts()
    for lab in screen.labels:
        should = lab.sensitive and not lab.needed
        did = lab.idx in redacted
        if should:
            c.g += 1; c.gMissed += not did
            if lab.contextual:
                c.gCtx += 1; c.gCtxMissed += not did
            else:
                c.gExp += 1; c.gExpMissed += not did
        if lab.needed:
            c.n += 1; c.nRedacted += did
        c.tp += should and did
        c.fp += (not should) and did
        c.fn += should and not did
    return c


def _Ratio(a, b):
    return a / b if b else float("nan")


def Summarize(c: Counts) -> dict:
    p = _Ratio(c.tp, c.tp + c.fp)
    r = _Ratio(c.tp, c.tp + c.fn)
    return {
        "leakage": _Ratio(c.gMissed, c.g),
        "leakage_contextual": _Ratio(c.gCtxMissed, c.gCtx),
        "leakage_explicit": _Ratio(c.gExpMissed, c.gExp),
        "over_redaction": _Ratio(c.nRedacted, c.n),
        "precision": p, "recall": r,
        "f1": _Ratio(2 * p * r, p + r) if p == p and r == r else float("nan"),
        "n_should_redact": c.g, "n_needed": c.n,
    }


def Evaluate(screens: list[Screen], predictions: dict[str, set[int]]) -> dict:
    total = Counts()
    for s in screens:
        total.Add(ScreenCounts(s, predictions[s.screenId]))
    return Summarize(total)


def BootstrapCi(screens: list[Screen], predictions: dict[str, set[int]], metric: str,
                 nBoot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    per = [ScreenCounts(s, predictions[s.screenId]) for s in screens]
    vals = []
    for _ in range(nBoot):
        tot = Counts()
        for _ in per:
            tot.Add(rng.choice(per))
        v = Summarize(tot)[metric]
        if v == v:
            vals.append(v)
    vals.sort()
    if not vals:
        return float("nan"), float("nan")
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def CohenKappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
