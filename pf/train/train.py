from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from pf.eval.metrics import Evaluate
from pf.model.features import LayoutRows, ScreenEncodings, Stack, Targets, TypeAndMask
from pf.model.student import ItemEncoder, ScreenLayer, Student
from pf.schema import classes, schema, Screen, ReadJsonl


@dataclass
class TrainConfig:
    epochs: int = 15
    batchScreens: int = 16
    lrEncoder: float = 5e-5
    lrHead: float = 5e-4
    weightDecay: float = 0.01
    warmup: float = 0.05
    lam: float = 1.0
    seed: int = 42
    useTask: bool = True
    useContext: bool = True
    itemChunk: int = 256
    fp16: bool = True
    calibrate: bool = True
    tauS: float = 0.5
    tauN: float = 0.5


def ClassWeights(screens: list[Screen], cap: float = 30.0) -> torch.Tensor:
    counts = torch.ones(len(classes))
    for s in screens:
        for l in s.labels:
            counts[classes.index(l.category)] += 1
    return (counts[0] / counts).clamp(max=cap)


tauSGrid = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
tauNGrid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def Redact(probs: dict, screens: list[Screen], tauS: float, tauN: float) -> dict:
    pw = {s.screenId: {it.idx for it in s.items if it.isPassword} for s in screens}
    return {sid: {i for i, (ps, pn) in pr.items() if ps >= tauS and pn < tauN} | pw[sid]
            for sid, (_, pr) in probs.items()}


def Calibrate(probs: dict, screens: list[Screen]):
    best = (-1.0, 0.5, 0.5, None)
    for ts in tauSGrid:
        for tn in tauNGrid:
            m = Evaluate(screens, Redact(probs, screens, ts, tn))
            f = m["f1"] if m["f1"] == m["f1"] else -1.0
            if f > best[0] or best[3] is None:
                best = (f, ts, tn, m)
    return best


@torch.no_grad()
def FoldThresholds(model: Student, tauS: float, tauN: float) -> None:
    sl = model.screenLayer
    sl.sensHead.bias[0] -= math.log((1 - tauS) / tauS)
    sl.needHead.bias[0] += math.log((1 - tauN) / tauN)


def BatchTensors(screens: list[Screen], tok, model: Student, device, chunk: int):
    per = [ScreenEncodings(s, tok) for s in screens]
    flat = [e for encs, _ in per for e in encs]
    ids, am, tt = (x.to(device) for x in Stack(flat))
    vecChunks = [model.EncodeItems(ids[i:i + chunk], am[i:i + chunk], tt[i:i + chunk])
                  for i in range(0, len(flat), chunk)]
    vecsFlat = torch.cat(vecChunks)
    positions, hiddenSize = schema["screen_positions"], schema["hidden_size"]
    batchSize = len(screens)
    vecs = torch.zeros(batchSize, positions, hiddenSize, device=device, dtype=vecsFlat.dtype)
    layout = torch.zeros(batchSize, positions, 5, device=device)
    types = torch.zeros(batchSize, positions, dtype=torch.int32, device=device)
    mask = torch.zeros(batchSize, positions, dtype=torch.int32, device=device)
    tsens = torch.zeros(batchSize, positions, len(classes), device=device)
    tneed = torch.zeros(batchSize, positions, device=device)
    valid = torch.zeros(batchSize, positions, device=device)
    pos = 0
    for b, (s, (encs, idxs)) in enumerate(zip(screens, per)):
        n = len(encs)
        vecs[b, :n] = vecsFlat[pos:pos + n]
        pos += n
        layout[b] = LayoutRows(s, idxs).to(device)
        t, m = TypeAndMask(len(idxs))
        types[b], mask[b] = t.to(device), m.to(device)
        ts, tn, v = Targets(s, idxs)
        tsens[b], tneed[b], valid[b] = ts.to(device), tn.to(device), v.to(device)
    return vecs, layout, types, mask, tsens, tneed, valid, [idxs for _, idxs in per]


def LossFn(sensLogits, needLogit, tsens, tneed, valid, cw, lam, posWeight=None):
    logq = F.log_softmax(sensLogits.float(), -1)
    kl = (tsens * (torch.log(tsens.clamp(min=1e-8)) - logq)).sum(-1)
    w = (tsens * cw).sum(-1)
    lSens = (kl * w * valid).sum() / valid.sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(needLogit.squeeze(-1).float(), tneed, reduction="none",
                                             pos_weight=posWeight)
    lNeed = (bce * valid).sum() / valid.sum().clamp(min=1)
    return lSens + lam * lNeed


@torch.no_grad()
def Predict(model: Student, screens: list[Screen], tok, device, tauS=0.5, tauN=0.5, chunk=256):
    model.eval()
    out = {}
    for i in range(0, len(screens), 16):
        batch = screens[i:i + 16]
        vecs, layout, types, mask, *_, idxLists = BatchTensors(batch, tok, model, device, chunk)
        sl, nl = model(vecs.float(), layout, types, mask)
        pSens = 1 - torch.softmax(sl.float(), -1)[..., 0]
        pNeed = torch.sigmoid(nl.float()).squeeze(-1)
        for b, s in enumerate(batch):
            probs, red = {}, set()
            for k, idx in enumerate(idxLists[b]):
                ps, pn = pSens[b, 2 + k].item(), pNeed[b, 2 + k].item()
                probs[idx] = (ps, pn)
                if ps >= tauS and pn < tauN:
                    red.add(idx)
            red |= {it.idx for it in s.items if it.isPassword}
            out[s.screenId] = (red, probs)
    return out


def Train(trainScreens, valScreens, tok, cfg: TrainConfig, itemEncoder=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    enc = itemEncoder or ItemEncoder.Pretrained()
    model = Student(enc, ScreenLayer(useTask=cfg.useTask, useContext=cfg.useContext)).to(device)
    opt = torch.optim.AdamW([
        {"params": model.itemEncoder.parameters(), "lr": cfg.lrEncoder},
        {"params": model.screenLayer.parameters(), "lr": cfg.lrHead}],
        weight_decay=cfg.weightDecay)
    steps = cfg.epochs * math.ceil(len(trainScreens) / cfg.batchScreens)
    warm = max(1, int(cfg.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    useAmp = cfg.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=useAmp)
    cw = ClassWeights(trainScreens).to(device)
    pw = None
    print("class weights", [round(x, 2) for x in cw.tolist()])
    best, bestState, bestTau = -1.0, None, (0.5, 0.5)
    for ep in range(cfg.epochs):
        model.train()
        order = trainScreens[:]
        random.shuffle(order)
        total = 0.0
        for i in range(0, len(order), cfg.batchScreens):
            batch = order[i:i + cfg.batchScreens]
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=useAmp):
                vecs, layout, types, mask, ts, tn, v, _ = BatchTensors(batch, tok, model, device, cfg.itemChunk)
                sl, nl = model(vecs, layout, types, mask)
                loss = LossFn(sl, nl, ts, tn, v, cw, cfg.lam, pw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(batch)
        msg = f"epoch {ep + 1}: train loss {total / len(order):.4f}"
        if valScreens:
            preds = Predict(model, valScreens, tok, device)
            m = Evaluate(valScreens, {k: v[0] for k, v in preds.items()})
            f, calTauS, calTauN, mc = Calibrate(preds, valScreens)
            msg += (f" | val@0.5 F1 {m['f1']:.3f} leak {m['leakage']:.3f} over {m['over_redaction']:.3f}"
                    f" | calibrated tau_s={calTauS} tau_n={calTauN} F1 {f:.3f} leak {mc['leakage']:.3f}"
                    f" over {mc['over_redaction']:.3f}")
            if f > best:
                best, bestTau = f, (calTauS, calTauN)
                bestState = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(msg, flush=True)
    if bestState is not None:
        model.load_state_dict(bestState)
    if cfg.calibrate and valScreens:
        FoldThresholds(model, *bestTau)
        print(f"folded thresholds tau_s={bestTau[0]} tau_n={bestTau[1]} into the heads (best val F1 {best:.3f})")
    cfg.tauS, cfg.tauN = bestTau
    return model


def Main():
    from pf.tokenize import LoadTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-task", action="store_true", dest="noTask")
    ap.add_argument("--no-context", action="store_true", dest="noContext")
    a = ap.parse_args()
    tok = LoadTokenizer(a.vocab)
    cfg = TrainConfig(epochs=a.epochs, seed=a.seed, useTask=not a.noTask, useContext=not a.noContext)
    tr = list(ReadJsonl(a.train))
    va = list(ReadJsonl(a.val)) if a.val else []
    model = Train(tr, va, tok, cfg)
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    Main()
