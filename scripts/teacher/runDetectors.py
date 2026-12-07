from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.schema import ReadJsonl


def Main():
    ap = argparse.ArgumentParser(description="Run the PII detectors on screens; record which flag each item")
    ap.add_argument("--screens", required=True, nargs="+", help="jsonl files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=-1, help="GPU index for the HF models, -1 = CPU")
    a = ap.parse_args()
    from pf.eval.baselines.textBaselines import GlinerBaseline, HFTokenClassBaseline, PresidioBaseline
    methods = {}
    for name, mk in (("presidio", lambda: PresidioBaseline()),
                     ("privauto", lambda: HFTokenClassBaseline(device=a.device)),
                     ("gliner", lambda: GlinerBaseline(device="cuda" if a.device >= 0 else None))):
        try:
            methods[name] = mk()
        except Exception as e:
            print(f"skipping {name}: {e}")
    print("detectors:", list(methods))
    votes: dict[str, dict[str, list[str]]] = {}
    n = 0
    for path in a.screens:
        for s in ReadJsonl(path):
            pw = {it.idx for it in s.items if it.isPassword}
            per: dict[str, list[str]] = {}
            for name, m in methods.items():
                for idx in m.Predict(s) - pw:
                    per.setdefault(str(idx), []).append(name)
            votes[s.screenId] = per
            n += 1
            if n % 200 == 0:
                print(n, "screens")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(votes), encoding="utf-8")
    print(f"{n} screens -> {a.out}")


if __name__ == "__main__":
    Main()
