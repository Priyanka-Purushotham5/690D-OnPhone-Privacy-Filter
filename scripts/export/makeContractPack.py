from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.formLabels import tasks, LabelFormScreen
from pf.data.treeCapture import LoadCaptures
from pf.data.serialize import ItemSegments, ScreenInput, TaskInput
from pf.data.synthPii import InjectPii
from pf.model.features import LayoutRows, ScreenEncodings, TypeAndMask
from pf.schema import repoRoot, schemaPath
from pf.tokenize import LoadTokenizer

capture = repoRoot / "data/captures/capture_2026-10-31.log"


def FixtureScreens(n: int = 20, seed: int = 0):
    caps = LoadCaptures(capture, "cap")
    caps[0].task = "Open the BBC news story"
    form = LoadCaptures(capture, "form", keepOffscreen=True)[-1]
    out = caps + [LabelFormScreen(form, t) for t in tasks]
    rng = random.Random(seed)
    for v in InjectPii(form, rng, variants=n, seed=seed):
        if len(out) >= n:
            break
        out.append(LabelFormScreen(v, rng.choice(list(tasks))))
    return out[:n]


def Fixture(screen, tok) -> dict:
    encs, idxs = ScreenEncodings(screen, tok)
    types, mask = TypeAndMask(len(idxs))
    items = []
    for i, e in zip(idxs, encs[2:]):
        a, b = ItemSegments(screen, i)
        items.append({"idx": i, "seg_a": a, "seg_b": b, "input_ids": e.inputIds,
                      "attention_mask": e.attentionMask, "token_type_ids": e.tokenTypeIds})
    return {
        "screen": {k: v for k, v in screen.ToDict().items() if k != "labels"},
        "task_input": TaskInput(screen), "task_enc": encs[0].__dict__,
        "screen_input": ScreenInput(screen), "screen_enc": encs[1].__dict__,
        "items": items,
        "layout": [[round(x, 6) for x in row] for row in LayoutRows(screen, idxs).tolist()],
        "type_ids": types.tolist(), "mask": mask.tolist(),
    }


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--stubs", default=str(repoRoot / "artifacts"))
    ap.add_argument("--out", default=str(repoRoot / "artifacts/contract_pack_v0"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = LoadTokenizer(a.vocab)
    with open(out / "golden_v0.jsonl", "w", encoding="utf-8") as f:
        for s in FixtureScreens():
            f.write(json.dumps(Fixture(s, tok), ensure_ascii=False) + "\n")
    shutil.copy(schemaPath, out / "schema.json")
    shutil.copy(a.vocab, out / "vocab.txt")
    for p in Path(a.stubs).glob("*_stub_*.tflite"):
        shutil.copy(p, out / p.name)
    for p in Path(a.stubs).glob("manifest_stub.json"):
        shutil.copy(p, out / p.name)
    print("contract pack written to", out, sorted(x.name for x in out.iterdir()))


if __name__ == "__main__":
    Main()
