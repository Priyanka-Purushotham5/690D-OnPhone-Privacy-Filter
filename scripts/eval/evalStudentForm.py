from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.eval.metrics import BootstrapCi, Evaluate
from pf.model.student import ItemEncoder, LoadCheckpoint, ScreenLayer, Student
from pf.schema import repoRoot, schema, ReadJsonl
from pf.tokenize import LoadTokenizer
from pf.train.train import Predict


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--testset", default=str(repoRoot / "data/form/form_testset_v0.jsonl"))
    ap.add_argument("--out")
    a = ap.parse_args()
    ck = LoadCheckpoint(a.ckpt)
    cfg = ck.get("config", {})
    model = Student(ItemEncoder.Random(), ScreenLayer(useTask=cfg.get("useTask", True),
                                                      useContext=cfg.get("useContext", True)))
    model.load_state_dict(ck["stateDict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    screens = list(ReadJsonl(a.testset))
    tok = LoadTokenizer(a.vocab)
    th = schema["thresholds"]
    preds = {k: v[0] for k, v in Predict(model, screens, tok, device, th["tau_s"], th["tau_n"]).items()}
    r = Evaluate(screens, preds)
    r["leakage_ci95"] = BootstrapCi(screens, preds, "leakage")
    r["over_redaction_ci95"] = BootstrapCi(screens, preds, "over_redaction")
    out = Path(a.out) if a.out else repoRoot / f"results/form_student_{Path(a.ckpt).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    Main()
