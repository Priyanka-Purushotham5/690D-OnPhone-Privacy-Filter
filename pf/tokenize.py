from __future__ import annotations

from dataclasses import dataclass

from pf.schema import schema

maxTokens = schema["max_item_tokens"]
maxA = 40


@dataclass
class Encoded:
    inputIds: list[int]
    attentionMask: list[int]
    tokenTypeIds: list[int]


def LoadTokenizer(vocabPath: str):
    from transformers import BertTokenizer
    with open(vocabPath, encoding="utf-8") as f:
        n = len({line.rstrip("\r\n") for line in f})
    for kw in ("vocab", "vocab_file"):
        try:
            tok = BertTokenizer(**{kw: vocabPath}, do_lower_case=True, strip_accents=None)
        except TypeError:
            continue
        if len(tok.get_vocab()) >= n:
            return tok
    raise RuntimeError(f"could not load {vocabPath} as a BERT vocabulary")


def _Wp(tok, text: str) -> list[int]:
    return tok.convert_tokens_to_ids(tok.tokenize(text))


def EncodePair(tok, segA: str, segB: str, length: int = maxTokens) -> Encoded:
    a = _Wp(tok, segA)[:maxA]
    b = _Wp(tok, segB)[: max(0, length - 3 - len(a))]
    ids = [tok.cls_token_id] + a + [tok.sep_token_id] + b + [tok.sep_token_id]
    types = [0] * (len(a) + 2) + [1] * (len(b) + 1)
    return _Pad(ids, types, length, tok.pad_token_id)


def EncodeSingle(tok, text: str, maxLen: int, length: int = maxTokens) -> Encoded:
    body = _Wp(tok, text)[: maxLen - 2]
    ids = [tok.cls_token_id] + body + [tok.sep_token_id]
    return _Pad(ids, [0] * len(ids), length, tok.pad_token_id)


def _Pad(ids, types, length, padId) -> Encoded:
    n = len(ids)
    return Encoded(
        inputIds=ids + [padId] * (length - n),
        attentionMask=[1] * n + [0] * (length - n),
        tokenTypeIds=types + [0] * (length - n),
    )
