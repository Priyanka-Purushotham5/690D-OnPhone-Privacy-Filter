from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from pf.model.features import LayoutRows, ScreenEncodings, TypeAndMask
from pf.schema import schema, Screen

batchSize = schema["item_batch"]
positions, hiddenSize = schema["screen_positions"], schema["hidden_size"]


def _Runner(path: Path, threads: int):
    from ai_edge_litert.interpreter import Interpreter
    it = Interpreter(model_path=str(path), num_threads=threads)
    r = it.get_signature_runner()
    names = sorted(r.get_input_details(), key=lambda n: int(n.rsplit("_", 1)[-1]))
    return r, names


class LiteRTFilter:

    def __init__(self, modelDir: str | Path, tag: str, tok, encPrec: str = "int8",
                 slPrec: str = "int8", threads: int = 4, useCache: bool = True):
        d = Path(modelDir)
        self.tok = tok
        self.enc, self.encIn = _Runner(d / f"item_encoder_{tag}_{encPrec}.tflite", threads)
        self.sl, self.slIn = _Runner(d / f"screen_layer_{tag}_{slPrec}.tflite", threads)
        self.useCache = useCache
        self.cache: dict[tuple, np.ndarray] = {}
        th = schema["thresholds"]
        self.tauS, self.tauN = th["tau_s"], th["tau_n"]

    def _Encode(self, encs) -> tuple[np.ndarray, int]:
        keys = [tuple(e.inputIds) for e in encs]
        todo = [k for k in dict.fromkeys(keys) if not (self.useCache and k in self.cache)]
        byKey = {eK: e for eK, e in zip(keys, encs)}
        batches = 0
        for i in range(0, len(todo), batchSize):
            chunk = [byKey[k] for k in todo[i:i + batchSize]]
            n = len(chunk)
            chunk = chunk + [chunk[-1]] * (batchSize - n)
            ids = np.array([e.inputIds for e in chunk], np.int32)
            am = np.array([e.attentionMask for e in chunk], np.int32)
            tt = np.array([e.tokenTypeIds for e in chunk], np.int32)
            out = self.enc(**dict(zip(self.encIn, [ids, am, tt])))
            vec = next(iter(out.values()))
            for k, v in zip(todo[i:i + n], vec[:n]):
                self.cache[k] = v
            batches += 1
        vecs = np.stack([self.cache[k] for k in keys]).astype(np.float32)
        if not self.useCache:
            self.cache.clear()
        return vecs, batches

    def Run(self, screen: Screen) -> dict:
        t0 = time.perf_counter()
        encs, idxs = ScreenEncodings(screen, self.tok)
        vecList, batches = self._Encode(encs)
        t1 = time.perf_counter()
        vecs = np.zeros((1, positions, hiddenSize), np.float32)
        vecs[0, :len(encs)] = vecList
        layout = LayoutRows(screen, idxs).numpy()[None].astype(np.float32)
        types, mask = TypeAndMask(len(idxs))
        out = self.sl(**dict(zip(self.slIn, [vecs, layout, types.numpy()[None], mask.numpy()[None]])))
        outs = list(out.values())
        s = next(o for o in outs if o.shape[-1] == len(schema["classes"]))
        n = next(o for o in outs if o.shape[-1] == 1)
        t2 = time.perf_counter()
        e = np.exp(s[0] - s[0].max(-1, keepdims=True))
        pSens = 1.0 - (e / e.sum(-1, keepdims=True))[:, 0]
        pNeed = 1.0 / (1.0 + np.exp(-n[0, :, 0]))
        probs, red = {}, set()
        for k, i in enumerate(idxs):
            ps, pn = float(pSens[2 + k]), float(pNeed[2 + k])
            probs[i] = (ps, pn)
            if ps >= self.tauS and pn < self.tauN:
                red.add(i)
        red |= {it.idx for it in screen.items if it.isPassword}
        return {"redacted": red, "probs": probs, "encoder_batches": batches,
                "encoder_ms": (t1 - t0) * 1e3, "screen_layer_ms": (t2 - t1) * 1e3,
                "total_ms": (t2 - t0) * 1e3}
