from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from pf.model.student import ItemEncoder, LoadCheckpoint, ScreenLayer, Student
from pf.schema import schema

batchSize, maxTokens = schema["item_batch"], schema["max_item_tokens"]
positions, hiddenSize = schema["screen_positions"], schema["hidden_size"]


class ItemEncoderExport(nn.Module):
    def __init__(self, enc: ItemEncoder):
        super().__init__()
        self.enc = enc

    def forward(self, inputIds, attentionMask, tokenTypeIds):
        return self.enc(inputIds.long(), attentionMask.long(), tokenTypeIds.long())


class ScreenLayerExport(nn.Module):
    def __init__(self, sl: ScreenLayer):
        super().__init__()
        self.sl = sl

    def forward(self, vecs, layout, typeIds, mask):
        return self.sl(vecs, layout, typeIds.long(), mask.long())


def ItemSample():
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(5, 30000, (batchSize, maxTokens), generator=g, dtype=torch.int32)
    am = torch.ones(batchSize, maxTokens, dtype=torch.int32); am[:, 40:] = 0
    tt = torch.zeros(batchSize, maxTokens, dtype=torch.int32); tt[:, 20:40] = 1
    return ids, am, tt


def ScreenSample():
    g = torch.Generator().manual_seed(1)
    vecs = torch.randn(1, positions, hiddenSize, generator=g)
    layout = torch.rand(1, positions, 5, generator=g)
    types = torch.full((1, positions), 3, dtype=torch.int32); types[0, 0] = 0; types[0, 1] = 1; types[0, 2:60] = 2
    mask = (types != 3).to(torch.int32)
    return vecs, layout, types, mask


def _Convert(module: nn.Module, sample, path: Path):
    try:
        import litert_torch as conv
    except ImportError:
        import ai_edge_torch as conv
    edge = conv.convert(module.eval(), sample)
    edge.export(str(path))
    return edge


recipes = {
    "int8": "dynamic_wi8_afp32",
    "int4": "dynamic_wi4_afp32",
}


def QuantizeTflite(fp32Path: Path, outPath: Path, kind: str) -> Path:
    from ai_edge_quantizer import quantizer, recipe
    qt = quantizer.Quantizer(str(fp32Path))
    qt.load_quantization_recipe(getattr(recipe, recipes[kind])())
    qt.quantize().export_model(str(outPath), overwrite=True)
    return outPath


def Export(student: Student, outDir: str | Path, tag: str, quant=("int8", "int4")) -> dict:
    out = Path(outDir); out.mkdir(parents=True, exist_ok=True)
    files = {}
    ie, sl = ItemEncoderExport(student.itemEncoder), ScreenLayerExport(student.screenLayer)
    for name, mod, sample in (("item_encoder", ie, ItemSample()), ("screen_layer", sl, ScreenSample())):
        p = out / f"{name}_{tag}_fp32.tflite"
        _Convert(mod, sample, p)
        files[f"{name}_fp32"] = p.name
        for kind in quant:
            if kind == "int4" and name == "screen_layer":
                continue
            pq = out / f"{name}_{tag}_{kind}.tflite"
            try:
                QuantizeTflite(p, pq, kind)
                files[f"{name}_{kind}"] = pq.name
            except Exception as e:
                print(f"{kind} quantization of {name} failed: {e}")
    manifest = {"tag": tag, "contract_version": schema["contract_version"], "files": files,
                "item_encoder_inputs": ["input_ids", "attention_mask", "token_type_ids"],
                "screen_layer_inputs": ["vecs", "layout", "type_ids", "mask"],
                "shapes": {"item": [batchSize, maxTokens], "screen": [1, positions, hiddenSize]}}
    (out / f"manifest_{tag}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--tag", default="stub")
    ap.add_argument("--stub", action="store_true", help="random weights (pretrained shapes)")
    ap.add_argument("--pretrained", action="store_true", help="pretrained MiniLM + random screen layer")
    ap.add_argument("--ckpt")
    ap.add_argument("--fp32-only", action="store_true", dest="fp32Only")
    a = ap.parse_args()
    if a.ckpt:
        student = Student(ItemEncoder.Random(), ScreenLayer())
        student.load_state_dict(LoadCheckpoint(a.ckpt)["stateDict"])
    elif a.pretrained:
        student = Student(ItemEncoder.Pretrained(), ScreenLayer())
    else:
        student = Student(ItemEncoder.Random(), ScreenLayer())
    if not a.ckpt:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": student.state_dict()}, Path(a.out) / f"student_{a.tag}.pt")
    print(json.dumps(Export(student, a.out, a.tag, quant=() if a.fp32Only else ("int8", "int4")), indent=2))


if __name__ == "__main__":
    Main()
