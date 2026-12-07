from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.formLabels import tasks, LabelFormScreen
from pf.data.treeCapture import LoadCaptures
from pf.data.synthPii import InjectPii
from pf.eval.metrics import BootstrapCi, Evaluate
from pf.schema import repoRoot, WriteJsonl

capture = repoRoot / "data/captures/capture_2026-10-31.log"


def BuildFormTestset(variants: int = 3, seed: int = 0):
    base = LoadCaptures(capture, "form", keepOffscreen=True)[-1]
    rng = random.Random(seed)
    screens = []
    for vScreen in [base] + InjectPii(base, rng, variants=variants, seed=seed):
        for task in tasks:
            screens.append(LabelFormScreen(vScreen, task))
    return screens


def OracleUnaware(s):
    return {l.idx for l in s.labels if l.sensitive}


def OracleAware(s):
    return {l.idx for l in s.labels if l.sensitive and not l.needed}


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-only", action="store_true", dest="oracleOnly")
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--out", default=str(repoRoot / "results/form_baselines.json"))
    ap.add_argument("--testset", help="evaluate on this labelled jsonl instead of building Form Lab")
    args = ap.parse_args()

    if args.testset:
        from pf.schema import ReadJsonl
        screens = list(ReadJsonl(args.testset))
    else:
        screens = BuildFormTestset(args.variants)
        WriteJsonl(screens, repoRoot / "data/form/form_testset_v0.jsonl")
    methods = {"oracle, task-unaware": OracleUnaware, "oracle, task-aware": OracleAware}
    if not args.oracleOnly:
        from pf.eval.baselines.textBaselines import (GlinerBaseline, HFTokenClassBaseline,
                                                      PresidioBaseline)
        for cls in (PresidioBaseline, HFTokenClassBaseline, GlinerBaseline):
            try:
                m = cls()
                methods[m.name] = m.Predict
            except Exception as e:
                print(f"skipping {cls.__name__}: {e}")

    results = {}
    for name, fn in methods.items():
        preds = {s.screenId: fn(s) for s in screens}
        r = Evaluate(screens, preds)
        r["leakage_ci95"] = BootstrapCi(screens, preds, "leakage")
        r["over_redaction_ci95"] = BootstrapCi(screens, preds, "over_redaction")
        results[name] = r
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"n_screens": len(screens), "results": results}, indent=2), encoding="utf-8")

    print(f"{len(screens)} screens ({len(tasks)} tasks)")
    print(f"{'method':32s} {'leak':>6s} {'leak_ctx':>8s} {'over_red':>8s} {'F1':>6s}")
    for name, r in results.items():
        print(f"{name:32s} {r['leakage']:6.2f} {r['leakage_contextual']:8.2f} "
              f"{r['over_redaction']:8.2f} {r['f1']:6.2f}")


if __name__ == "__main__":
    Main()
