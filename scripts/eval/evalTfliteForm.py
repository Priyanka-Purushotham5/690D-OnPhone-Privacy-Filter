from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.eval.metrics import BootstrapCi, Evaluate
from pf.runtime.litertFilter import LiteRTFilter
from pf.schema import repoRoot, ReadJsonl
from pf.tokenize import LoadTokenizer

precisionVariants = [("fp32", "fp32"), ("int8", "int8"), ("int4", "int8")]


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with the exported .tflite files")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--testset", default=str(repoRoot / "data/form/form_testset_v0.jsonl"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    tok = LoadTokenizer(a.vocab)
    screens = list(ReadJsonl(a.testset))
    results = {}
    for encP, slP in precisionVariants:
        if not (Path(a.dir) / f"item_encoder_{a.tag}_{encP}.tflite").exists():
            print("skip", encP, "(file missing)")
            continue
        f = LiteRTFilter(a.dir, a.tag, tok, encP, slP, threads=a.threads, useCache=False)
        preds, ms = {}, []
        for s in screens:
            r = f.Run(s)
            preds[s.screenId] = r["redacted"]
            ms.append(r["total_ms"])
        m = Evaluate(screens, preds)
        m["leakage_ci95"] = BootstrapCi(screens, preds, "leakage")
        m["over_redaction_ci95"] = BootstrapCi(screens, preds, "over_redaction")
        m["median_ms_per_screen_no_cache"] = round(statistics.median(ms), 1)
        results[f"encoder_{encP}+screen_{slP}"] = m
        print(f"{encP:5s} leak {m['leakage']:.3f} ctx {m['leakage_contextual']:.3f} "
              f"over {m['over_redaction']:.3f} F1 {m['f1']:.3f} | {m['median_ms_per_screen_no_cache']} ms/screen")
    out = Path(a.out or repoRoot / f"results/form_tflite_{a.tag}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    Main()
