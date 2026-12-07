from __future__ import annotations

import argparse
import glob
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.androidControl import LoadAndroidcontrol
from pf.data.split import SplitScreens
from pf.data.synthPii import InjectPii
from pf.schema import repoRoot, WriteJsonl

formWords = re.compile(r"\b(address|street|zip|postal|pin ?code|city|checkout|shipping|delivery|billing|card number|"
                        r"cvv|expiry|full name|first name|last name|email|phone|mobile|sign ?up|register|"
                        r"profile|password|date of birth|payment)\b", re.I)


def FormScore(s) -> int:
    edits = sum(it.editable for it in s.items)
    words = sum(bool(formWords.search(it.VisibleText() or it.resourceId)) for it in s.items)
    return edits * 2 + words


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--skip-first", type=int, default=3, dest="skipFirst")
    ap.add_argument("--max", type=int, default=1200)
    ap.add_argument("--min-score", type=int, default=6, dest="minScore")
    ap.add_argument("--per-episode", type=int, default=2, dest="perEpisode")
    ap.add_argument("--variants", type=int, default=1)
    ap.add_argument("--out", default=str(repoRoot / "data/mined"))
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.dir}/android_control*"))[a.skipFirst:]
    print("shards:", [Path(f).name for f in files], flush=True)
    rng = random.Random(1)
    kept, perEp, seen = [], Counter(), 0
    for f in files:
        for s in LoadAndroidcontrol(f, 10 ** 9, seed=1, perEpisode=100):
            seen += 1
            if FormScore(s) < a.minScore or perEp[s.episodeId] >= a.perEpisode:
                continue
            perEp[s.episodeId] += 1
            s.screenId = "m" + s.screenId
            kept.append(s)
            if len(kept) >= a.max:
                break
        print(f"{Path(f).name}: seen {seen}, kept {len(kept)}", flush=True)
        if len(kept) >= a.max:
            break
    SplitScreens(kept)
    kept = [s for s in kept if s.split != "test"]
    out = []
    for s in kept:
        out.append(s)
        out += [v for v in InjectPii(s, rng, variants=a.variants, seed=1) if v.syntheticSpans]
    for name in ("train", "val"):
        WriteJsonl([s for s in out if s.split == name], Path(a.out) / f"{name}.jsonl")
    print(Counter(s.split for s in out), "apps:", len({s.appPackage for s in out}),
          "edit fields:", sum(it.editable for s in kept for it in s.items))


if __name__ == "__main__":
    Main()
