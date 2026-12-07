from __future__ import annotations

import torch
from torch import nn

from pf.schema import CamelKeys, classes, schema

hiddenSize = schema["hidden_size"]
positions = schema["screen_positions"]
nLayout = len(schema["layout_features"])
typePad = schema["type_ids"]["pad"]


def MinilmConfig():
    from transformers import BertConfig
    return BertConfig(vocab_size=schema["tokenizer"]["vocab_size"], hidden_size=hiddenSize,
                      num_hidden_layers=6, num_attention_heads=12, intermediate_size=1536,
                      max_position_embeddings=512, type_vocab_size=2)


class ItemEncoder(nn.Module):
    def __init__(self, bert: nn.Module):
        super().__init__()
        self.bert = bert

    @classmethod
    def Pretrained(cls, nameOrPath: str = schema["tokenizer"]["hf_model"]):
        from transformers import BertModel
        return cls(BertModel.from_pretrained(nameOrPath, add_pooling_layer=False))

    @classmethod
    def Random(cls, seed: int = 0):
        from transformers import BertModel
        torch.manual_seed(seed)
        return cls(BertModel(MinilmConfig(), add_pooling_layer=False))

    def forward(self, inputIds, attentionMask, tokenTypeIds):
        hs = self.bert(input_ids=inputIds, attention_mask=attentionMask,
                       token_type_ids=tokenTypeIds).last_hidden_state
        pool = (attentionMask * (1 - tokenTypeIds)).unsqueeze(-1).to(hs.dtype)
        return (hs * pool).sum(1) / pool.sum(1).clamp(min=1.0)


class ScreenLayer(nn.Module):
    def __init__(self, layers: int = 2, heads: int = 6, ff: int = 768, dropout: float = 0.1,
                 useTask: bool = True, useContext: bool = True):
        super().__init__()
        self.useTask, self.useContext = useTask, useContext
        self.typeEmb = nn.Embedding(4, hiddenSize)
        self.layout = nn.Linear(nLayout, hiddenSize)
        layer = nn.TransformerEncoderLayer(hiddenSize, heads, ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.mlp = nn.Sequential(nn.Linear(hiddenSize, hiddenSize), nn.GELU(), nn.Linear(hiddenSize, hiddenSize))
        self.norm = nn.LayerNorm(hiddenSize)
        self.sensHead = nn.Linear(hiddenSize, len(classes))
        self.needHead = nn.Linear(hiddenSize, 1)

    def forward(self, vecs, layout, typeIds, mask):
        x = vecs + self.typeEmb(typeIds) + self.layout(layout)
        if self.useContext:
            m = mask
            if not self.useTask:
                m = m * (typeIds != schema["type_ids"]["task"]).to(m.dtype)
            bias = (1.0 - m.to(x.dtype))[:, None, :] * -1e4
            bias = bias.repeat_interleave(self.encoder.layers[0].self_attn.num_heads, 0)
            bias = bias.expand(-1, x.shape[1], -1)
            x = self.encoder(x, mask=bias)
        else:
            x = x + self.mlp(x)
        x = self.norm(x)
        return self.sensHead(x), self.needHead(x)


class Student(nn.Module):
    def __init__(self, itemEncoder: ItemEncoder, screenLayer: ScreenLayer):
        super().__init__()
        self.itemEncoder = itemEncoder
        self.screenLayer = screenLayer

    def EncodeItems(self, inputIds, attentionMask, tokenTypeIds):
        return self.itemEncoder(inputIds, attentionMask, tokenTypeIds)

    def forward(self, vecs, layout, typeIds, mask):
        return self.screenLayer(vecs, layout, typeIds, mask)


def CountParams(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


stateKeyNames = {"item_encoder": "itemEncoder", "screen_layer": "screenLayer", "type_emb": "typeEmb",
                 "sens_head": "sensHead", "need_head": "needHead"}


def StateKey(key: str) -> str:
    return ".".join(stateKeyNames.get(part, part) for part in key.split("."))


def LoadCheckpoint(path) -> dict:
    ck = torch.load(path, map_location="cpu")
    return {"stateDict": {StateKey(k): v for k, v in ck["state_dict"].items()},
            "config": CamelKeys(ck.get("config", {}))}
