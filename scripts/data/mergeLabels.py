from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.synthPii import typeToClass
from pf.schema import ItemLabel, ReadJsonl, WriteJsonl

money = re.compile(r"[$€£₹]\s?\d|\d[\d,]*\.\d{2}\b")


def _Upgrade(lab: ItemLabel, category: str, p: float) -> ItemLabel:
    return ItemLabel(idx=lab.idx, sensitive=True,
                     category=lab.category if lab.sensitive else category,
                     needed=lab.needed, pSensitive=max(lab.pSensitive or 0.0, p),
                     pNeeded=lab.pNeeded, contextual=lab.contextual, source=lab.source)


def Merge(screens, det: dict | None, minVotes: int) -> Counter:
    stats = Counter()
    for s in screens:
        labels = s.LabelMap()
        for sp in s.syntheticSpans:
            lab = labels.get(sp.idx)
            if lab is not None:
                if not lab.sensitive:
                    stats["synthetic_upgraded"] += 1
                labels[sp.idx] = _Upgrade(lab, typeToClass.get(sp.type, "IDENTIFIER"), 0.95)
        for idxS, methods in (det or {}).get(s.screenId, {}).items():
            idx = int(idxS)
            lab = labels.get(idx)
            if lab is None or len(methods) < minVotes:
                continue
            if not lab.sensitive:
                stats["detector_upgraded"] += 1
                text = s.Item(idx).VisibleText()
                labels[idx] = _Upgrade(lab, "FINANCIAL" if money.search(text) else "IDENTIFIER", 0.9)
        s.labels = sorted(labels.values(), key=lambda l: l.idx)
        stats["items"] += len(s.labels)
        stats["sensitive"] += sum(l.sensitive for l in s.labels)
        stats["needed"] += sum(l.needed for l in s.labels)
    return stats


def Main():
    ap = argparse.ArgumentParser(description="Add synthetic-PII and detector labels to teacher labels")
    ap.add_argument("--teacher", required=True, help="teacher-labelled jsonl")
    ap.add_argument("--detectors", help="detector votes json from run_detectors.py")
    ap.add_argument("--min-votes", type=int, default=2, dest="minVotes")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    screens = list(ReadJsonl(a.teacher))
    det = json.loads(Path(a.detectors).read_text(encoding="utf-8")) if a.detectors else None
    stats = Merge(screens, det, a.minVotes)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    WriteJsonl(screens, a.out)
    print(f"{len(screens)} screens -> {a.out}", dict(stats))


if __name__ == "__main__":
    Main()
