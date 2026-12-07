from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.eval.metrics import Evaluate
from pf.model.student import ItemEncoder, LoadCheckpoint, ScreenLayer, Student
from pf.schema import ReadJsonl
from pf.tokenize import LoadTokenizer
from pf.train.train import FoldThresholds, Predict, Redact

grid = [round(0.05 * i, 2) for i in range(1, 20)]


@torch.no_grad()
def Unfold(model: Student, tauS: float, tauN: float) -> None:
    sl = model.screenLayer
    sl.sensHead.bias[0] += math.log((1 - tauS) / tauS)
    sl.needHead.bias[0] -= math.log((1 - tauN) / tauN)


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--max-over", type=float, default=0.10, dest="maxOver")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ck = LoadCheckpoint(a.ckpt)
    cfg = ck.get("config", {})
    model = Student(ItemEncoder.Random(), ScreenLayer(useTask=cfg.get("useTask", True),
                                                      useContext=cfg.get("useContext", True)))
    model.load_state_dict(ck["stateDict"])
    old = (cfg.get("tauS", 0.5), cfg.get("tauN", 0.5))
    Unfold(model, *old)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    tok = LoadTokenizer(a.vocab)
    screens = [s for p in a.calib for s in ReadJsonl(p)]
    probs = Predict(model, screens, tok, device)

    rows = []
    for ts in grid:
        for tn in grid:
            m = Evaluate(screens, Redact(probs, screens, ts, tn))
            f = m["f1"] if m["f1"] == m["f1"] else 0.0
            rows.append((ts, tn, f, m["leakage"], m["over_redaction"]))
    ok = [r for r in rows if r[4] <= a.maxOver]
    best = max(ok or rows, key=lambda r: (r[2], -r[4]) if ok else (-r[4], r[2]))
    prev = Evaluate(screens, Redact(probs, screens, *old))
    print(json.dumps({"calib": a.calib, "n_screens": len(screens), "max_over": a.maxOver,
                      "previous": {"tau_s": old[0], "tau_n": old[1], "f1": prev["f1"],
                                   "leakage": prev["leakage"], "over_redaction": prev["over_redaction"]},
                      "chosen": {"tau_s": best[0], "tau_n": best[1], "f1": best[2],
                                 "leakage": best[3], "over_redaction": best[4]}}, indent=2))

    model.cpu()
    FoldThresholds(model, best[0], best[1])
    cfg = {**cfg, "tauS": best[0], "tauN": best[1], "calibratedOn": a.calib, "maxOver": a.maxOver}
    torch.save({"state_dict": model.state_dict(), "config": cfg}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    Main()
