from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pf.data.serialize import SerializeForTeacher
from pf.schema import classes, repoRoot, ItemLabel, Screen, ReadJsonl, WriteJsonl

promptPath = repoRoot / "prompts" / "teacher_prompt_v1.txt"
promptVersion = "v1"

outputSchema = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"idx": {"type": "integer"}, "sensitive": {"type": "boolean"},
                       "category": {"type": "string", "enum": classes},
                       "needed": {"type": "boolean"}},
        "required": ["idx", "sensitive", "category", "needed"]}}},
    "required": ["items"],
}


@dataclass
class TeacherConfig:
    model: str = "Qwen/Qwen3-8B"
    maxModelLen: int = 8192
    maxNewTokens: int = 2048
    gpuMemoryUtilization: float = 0.90
    quantization: str | None = None
    batchSize: int = 32


def BuildPrompt(screen: Screen) -> str:
    template = promptPath.read_text(encoding="utf-8")
    return template.replace("{screen}", SerializeForTeacher(screen))


class Backend(Protocol):
    def Generate(self, prompts: list[str]) -> list[tuple[str, list]]:
        pass


class VLLMBackend:
    def __init__(self, cfg: TeacherConfig):
        from vllm import LLM
        self.cfg = cfg
        self.llm = LLM(model=cfg.model, max_model_len=cfg.maxModelLen,
                       gpu_memory_utilization=cfg.gpuMemoryUtilization,
                       quantization=cfg.quantization)
        self.tok = self.llm.get_tokenizer()
        self.params = self._SamplingParams()

    def _SamplingParams(self):
        from vllm import SamplingParams
        common = dict(temperature=0.0, max_tokens=self.cfg.maxNewTokens, logprobs=5)
        try:
            from vllm.sampling_params import GuidedDecodingParams
            return SamplingParams(**common, guided_decoding=GuidedDecodingParams(json=outputSchema))
        except Exception:
            pass
        try:
            from vllm.sampling_params import StructuredOutputsParams
            return SamplingParams(**common, structured_outputs=StructuredOutputsParams(json=outputSchema))
        except Exception:
            return SamplingParams(**common)

    def _Chat(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        kw = {}
        if "qwen3" in self.cfg.model.lower():
            kw["enable_thinking"] = False
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def Generate(self, prompts):
        outs = self.llm.generate([self._Chat(p) for p in prompts], self.params)
        res = []
        for o in outs:
            c = o.outputs[0]
            steps = []
            for tid, lp in zip(c.token_ids, c.logprobs or []):
                top = {self.tok.decode([k]).strip(): v.logprob for k, v in lp.items()}
                steps.append((self.tok.decode([tid]), top))
            res.append((c.text, steps))
        return res


def SoftProbs(steps: list) -> list[dict]:
    out, cur, text = [], {}, ""
    for tokText, top in steps:
        m = re.search(r'"(sensitive|needed)"\s*:\s*$', text)
        if m and tokText.strip().startswith(("true", "false")):
            lt, lf = top.get("true"), top.get("false")
            if lt is not None and lf is not None:
                p = math.exp(lt) / (math.exp(lt) + math.exp(lf))
            else:
                p = 0.95 if tokText.strip().startswith("true") else 0.05
            cur[m.group(1)] = p
            if m.group(1) == "needed":
                out.append(cur); cur = {}
        text += tokText
    return out


def ParseAndValidate(screen: Screen, text: str, probs: list[dict] | None = None) -> list[ItemLabel]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in output")
    data = json.loads(m.group(0))
    items = data["items"]
    want = [it.idx for it in screen.items]
    got = [e["idx"] for e in items]
    if sorted(got) != sorted(want) or len(set(got)) != len(got):
        raise ValueError(f"index mismatch: want {len(want)} got {len(got)}")
    labels = []
    for k, e in enumerate(items):
        cat = e["category"] if e["category"] in classes else "NONE"
        sens = bool(e["sensitive"]) and cat != "NONE"
        p = (probs[k] if probs and k < len(probs) else {})
        labels.append(ItemLabel(idx=e["idx"], sensitive=sens, category=cat if sens else "NONE",
                                needed=bool(e["needed"]),
                                pSensitive=p.get("sensitive", 0.95 if sens else 0.05),
                                pNeeded=p.get("needed", 0.95 if e["needed"] else 0.05),
                                source="teacher"))
    labels.sort(key=lambda l: l.idx)
    return labels


def CacheKey(screen: Screen) -> str:
    import hashlib
    return f"{screen.screenId}:{hashlib.sha1(BuildPrompt(screen).encode()).hexdigest()[:12]}"


def LabelScreens(screens: list[Screen], backend: Backend, cachePath: str | Path,
                  batchSize: int = 32) -> list[Screen]:
    cachePath = Path(cachePath)
    done = {CacheKey(s): s for s in ReadJsonl(cachePath)} if cachePath.exists() else {}
    todo = [s for s in screens if CacheKey(s) not in done]
    failed = []
    for start in range(0, len(todo), batchSize):
        batch = todo[start:start + batchSize]
        for attempt in (1, 2):
            if not batch:
                break
            outs = backend.Generate([BuildPrompt(s) for s in batch])
            retry = []
            for s, (text, steps) in zip(batch, outs):
                try:
                    s.labels = ParseAndValidate(s, text, SoftProbs(steps))
                    done[CacheKey(s)] = s
                except Exception:
                    (retry if attempt == 1 else failed).append(s)
            batch = retry
        WriteJsonl(done.values(), cachePath)
    print(f"labelled {len(todo) - len(failed)} screens, {len(screens) - len(todo)} from cache; "
          f"dropped {len(failed)} after retry")
    return [done[CacheKey(s)] for s in screens if CacheKey(s) in done]
