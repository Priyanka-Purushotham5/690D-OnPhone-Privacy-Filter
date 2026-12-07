from __future__ import annotations

import torch

from pf.data.serialize import ItemSegments, ScreenInput, TaskInput
from pf.schema import classToId, schema, Screen
from pf.tokenize import Encoded, EncodePair, EncodeSingle

positions = schema["screen_positions"]
maxItems = schema["max_items"]
typeIdMap = schema["type_ids"]


def ScreenEncodings(screen: Screen, tok) -> tuple[list[Encoded], list[int]]:
    encs = [EncodeSingle(tok, TaskInput(screen), schema["max_task_tokens"]),
            EncodeSingle(tok, ScreenInput(screen), schema["max_screen_tokens"])]
    idxs = [it.idx for it in screen.items[:maxItems]]
    for i in idxs:
        a, b = ItemSegments(screen, i)
        encs.append(EncodePair(tok, a, b))
    return encs, idxs


def LayoutRows(screen: Screen, idxs: list[int]) -> torch.Tensor:
    w, h = screen.screenSize
    out = torch.zeros(positions, 5)
    for k, i in enumerate(idxs):
        it = screen.Item(i)
        l, t, r, b = it.bounds
        out[2 + k] = torch.tensor([l / w, t / h, r / w, b / h, min(it.depth, 32) / 32])
    return out


def TypeAndMask(nItems: int) -> tuple[torch.Tensor, torch.Tensor]:
    types = torch.full((positions,), typeIdMap["pad"], dtype=torch.int32)
    types[0], types[1] = typeIdMap["task"], typeIdMap["screen"]
    types[2:2 + nItems] = typeIdMap["item"]
    mask = (types != typeIdMap["pad"]).to(torch.int32)
    return types, mask


def Stack(encs: list[Encoded]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.tensor([e.inputIds for e in encs], dtype=torch.int32)
    am = torch.tensor([e.attentionMask for e in encs], dtype=torch.int32)
    tt = torch.tensor([e.tokenTypeIds for e in encs], dtype=torch.int32)
    return ids, am, tt


def Targets(screen: Screen, idxs: list[int]):
    nCls = len(classToId)
    sens = torch.zeros(positions, nCls)
    need = torch.zeros(positions)
    valid = torch.zeros(positions)
    labels = screen.LabelMap()
    for k, i in enumerate(idxs):
        lab = labels.get(i)
        if lab is None:
            continue
        hard = lab.source in ("human", "synthetic") or lab.pSensitive is None
        ps = (1.0 if lab.sensitive else 0.0) if hard else lab.pSensitive
        pn = (1.0 if lab.needed else 0.0) if hard or lab.pNeeded is None else lab.pNeeded
        cat = classToId[lab.category] if lab.category != "NONE" else None
        if cat is None:
            sens[2 + k, 0] = 1.0
        else:
            sens[2 + k, 0] = 1.0 - ps
            sens[2 + k, cat] = ps
        need[2 + k] = pn
        valid[2 + k] = 1.0
    return sens, need, valid
