from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.synthForms import MakeFormScreen
from pf.schema import WriteJsonl


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1200, dest="nTrain")
    ap.add_argument("--n-val", type=int, default=150, dest="nVal")
    ap.add_argument("--out", default="data/synthforms")
    a = ap.parse_args()
    for split, start, n in (("train", 100000, a.nTrain), ("val", 900000, a.nVal)):
        screens = [MakeFormScreen(start + i) for i in range(n)]
        WriteJsonl(screens, Path(a.out) / f"{split}.jsonl")
        c = Counter()
        for s in screens:
            c["items"] += len(s.items)
            c["sensitive"] += sum(l.sensitive for l in s.labels)
            c["needed"] += sum(l.needed for l in s.labels)
            c["needed_and_sensitive"] += sum(l.needed and l.sensitive for l in s.labels)
        print(split, len(screens), dict(c))


if __name__ == "__main__":
    Main()
