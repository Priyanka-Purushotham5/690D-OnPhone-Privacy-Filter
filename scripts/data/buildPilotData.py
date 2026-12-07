from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.androidControl import LoadAndroidcontrol
from pf.data.split import SplitScreens
from pf.data.synthPii import InjectPii
from pf.schema import repoRoot, WriteJsonl


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--screens", type=int, default=2500, help="original screens before PII variants")
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(repoRoot / "data/pilot"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    screens = []
    for s in LoadAndroidcontrol(a.glob, a.screens, seed=a.seed):
        screens.append(s)
        screens += [v for v in InjectPii(s, rng, variants=a.variants, seed=a.seed) if v.syntheticSpans]
    SplitScreens(screens)
    for name in ("train", "val", "test"):
        part = [s for s in screens if s.split == name]
        WriteJsonl(part, Path(a.out) / f"{name}.jsonl")
    print(Counter(s.split for s in screens), "apps:", len({s.appPackage for s in screens}),
          "items:", sum(len(s.items) for s in screens))


if __name__ == "__main__":
    Main()
