from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.eval.metrics import BootstrapCi, CohenKappa, Evaluate
from pf.schema import repoRoot, ReadJsonl
from pf.teacher.label import TeacherConfig, VLLMBackend, LabelScreens


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--form", action="store_true")
    ap.add_argument("--split", nargs="*", default=[])
    ap.add_argument("--src", default="data/pilot")
    ap.add_argument("--dst", default="data/teacher")
    a = ap.parse_args()
    backend = VLLMBackend(TeacherConfig(model=a.model, quantization=a.quantization))
    tag = a.model.split("/")[-1]

    if a.form:
        gold = list(ReadJsonl(repoRoot / "data/form/form_testset_v0.jsonl"))
        fresh = copy.deepcopy(gold)
        for s in fresh:
            s.labels = []
        labelled = LabelScreens(fresh, backend, repoRoot / f"data/teacher/form_{tag}.jsonl")
        byId = {s.screenId: s for s in labelled}
        gS, tS, gN, tN = [], [], [], []
        preds = {}
        for g in gold:
            t = byId.get(g.screenId)
            if t is None:
                continue
            tm = t.LabelMap()
            preds[g.screenId] = {l.idx for l in t.labels if l.sensitive and not l.needed}
            for l in g.labels:
                gS.append(l.sensitive); tS.append(tm[l.idx].sensitive)
                gN.append(l.needed); tN.append(tm[l.idx].needed)
        kept = [g for g in gold if g.screenId in preds]
        r = Evaluate(kept, preds)
        r["kappa_sensitive"] = CohenKappa(gS, tS)
        r["kappa_needed"] = CohenKappa(gN, tN)
        r["leakage_ci95"] = BootstrapCi(kept, preds, "leakage")
        r["over_redaction_ci95"] = BootstrapCi(kept, preds, "over_redaction")
        out = repoRoot / f"results/form_teacher_{tag}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(json.dumps(r, indent=2))

    for split in a.split:
        screens = list(ReadJsonl(repoRoot / a.src / f"{split}.jsonl"))
        LabelScreens(screens, backend, repoRoot / a.dst / f"{split}.jsonl")


if __name__ == "__main__":
    Main()
