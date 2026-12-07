from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.eval.metrics import BootstrapCi, CohenKappa, Evaluate
from pf.schema import ItemLabel, repoRoot, ReadJsonl, WriteJsonl

explicit = re.compile(
    r"[\w.+-]+@[\w-]+\.[\w.]+"
    r"|\+?\d[\d\s().-]{6,}\d"
    r"|[$€£₹]\s?\d|\d[\d,]*\.\d{2}\b"
    r"|\b\d{5}(?:-\d{4})?\b"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    r"|•{3,}|\*{3,}")


def Main():
    ap = argparse.ArgumentParser(description="Turn the labelling page's export into a human-labelled test set")
    ap.add_argument("--screens", required=True, help="the teacher-labelled jsonl that was loaded in the page")
    ap.add_argument("--labels", required=True, help="hand_labels.json downloaded from the page")
    ap.add_argument("--out", default=str(repoRoot / "data/handlabel/test_human.jsonl"))
    a = ap.parse_args()
    exp = json.loads(Path(a.labels).read_text(encoding="utf-8"))
    teacher, human = [], []
    for s in ReadJsonl(a.screens):
        if not exp["done"].get(s.screenId):
            continue
        teacher.append(s)
        h = s.__class__(**{**s.__dict__})
        labs = []
        for l in exp["labels"][s.screenId]:
            text = s.Item(l["idx"]).VisibleText()
            sens = bool(l["sensitive"])
            labs.append(ItemLabel(idx=l["idx"], sensitive=sens, category=l["category"] if sens else "NONE",
                                  needed=bool(l["needed"]), contextual=(not explicit.search(text)) if sens else None,
                                  source="human"))
        h.labels = labs
        human.append(h)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    WriteJsonl(human, a.out)
    preds = {t.screenId: {l.idx for l in t.labels if l.sensitive and not l.needed} for t in teacher}
    for h in human:
        preds[h.screenId] |= {it.idx for it in h.items if it.isPassword}
    r = Evaluate(human, preds)
    r["leakage_ci95"] = BootstrapCi(human, preds, "leakage")
    r["over_redaction_ci95"] = BootstrapCi(human, preds, "over_redaction")
    ts, hs, tn, hn = [], [], [], []
    for t, h in zip(teacher, human):
        tm = t.LabelMap()
        for l in h.labels:
            if l.idx in tm:
                ts.append(tm[l.idx].sensitive); hs.append(l.sensitive)
                tn.append(tm[l.idx].needed); hn.append(l.needed)
    r["kappa_sensitive"], r["kappa_needed"] = CohenKappa(hs, ts), CohenKappa(hn, tn)
    r["n_screens"], r["n_items"] = len(human), sum(len(h.items) for h in human)
    pre = [l for sid in exp["done"] if exp["done"][sid] for l in exp["labels"].get(sid, []) if "prefill_needed" in l]
    if pre:
        r["prefill"] = {
            "n_screens": sum(1 for sid in exp["done"] if exp["done"][sid]
                             and any("prefill_needed" in l for l in exp["labels"].get(sid, []))),
            "n_items": len(pre),
            "needed_changed": sum(l["needed"] != l["prefill_needed"] for l in pre),
            "sensitive_changed": sum(l["sensitive"] != l["prefill_sensitive"] for l in pre),
            "kappa_needed": CohenKappa([l["needed"] for l in pre], [l["prefill_needed"] for l in pre]),
        }
    out = repoRoot / "results/human_test_teacher.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"{len(human)} hand-labelled screens -> {a.out}")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    Main()
