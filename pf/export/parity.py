from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pf.export.toLitert import ItemEncoderExport, ScreenLayerExport, ItemSample, ScreenSample
from pf.model.student import ItemEncoder, LoadCheckpoint, ScreenLayer, Student


def RunTflite(path: Path, inputs: list[np.ndarray]) -> list[np.ndarray]:
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path))
    runner = it.get_signature_runner()
    names = list(runner.get_input_details().keys())
    names.sort(key=lambda n: int(n.rsplit("_", 1)[-1]) if n.rsplit("_", 1)[-1].isdigit() else n)
    out = runner(**{n: x for n, x in zip(names, inputs)})
    return [out[k] for k in sorted(out)]


def Check(ckpt: str, d: str, tag: str) -> dict:
    student = Student(ItemEncoder.Random(), ScreenLayer())
    student.load_state_dict(LoadCheckpoint(ckpt)["stateDict"])
    student.eval()
    ie, sl = ItemEncoderExport(student.itemEncoder).eval(), ScreenLayerExport(student.screenLayer).eval()
    xsI, xsS = ItemSample(), ScreenSample()
    with torch.no_grad():
        refI = ie(*xsI).numpy()
        refS, refN = (t.numpy() for t in sl(*xsS))
    mask = xsS[3].numpy()[0].astype(bool)
    report = {}
    for prec in ("fp32", "int8", "int4"):
        p = Path(d) / f"item_encoder_{tag}_{prec}.tflite"
        if p.exists():
            (out,) = RunTflite(p, [x.numpy() for x in xsI])
            report[f"item_encoder_{prec}_maxdiff"] = float(np.abs(out - refI).max())
            report[f"item_encoder_{prec}_cosine"] = float(
                (out * refI).sum(-1).mean() / (np.linalg.norm(out, axis=-1) * np.linalg.norm(refI, axis=-1)).mean())
        p = Path(d) / f"screen_layer_{tag}_{prec}.tflite"
        if p.exists():
            outs = RunTflite(p, [x.numpy() for x in xsS])
            sOut = next(o for o in outs if o.shape[-1] == 6)
            nOut = next(o for o in outs if o.shape[-1] == 1)
            report[f"screen_layer_{prec}_maxdiff"] = float(max(np.abs(sOut - refS)[0][mask].max(),
                                                               np.abs(nOut - refN)[0][mask].max()))
            dec = lambda s, n: ((1 - _Softmax(s)[..., 0]) >= .5) & (_Sigmoid(n[..., 0]) < .5)
            report[f"screen_layer_{prec}_decision_agreement"] = float(
                (dec(sOut, nOut)[0][mask] == dec(refS, refN)[0][mask]).mean())
    report["fp32_pass"] = all(v <= 1e-4 for k, v in report.items() if k.endswith("fp32_maxdiff"))
    return report


def _Softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _Sigmoid(x):
    return 1 / (1 + np.exp(-x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", default="artifacts")
    ap.add_argument("--tag", default="stub")
    a = ap.parse_args()
    print(json.dumps(Check(a.ckpt, a.dir, a.tag), indent=2))
