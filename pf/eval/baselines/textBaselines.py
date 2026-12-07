from __future__ import annotations

from pf.schema import Screen

glinerLabels = ["person", "email", "phone number", "address", "street address", "city",
                 "zip code", "date of birth", "credit card number", "bank account number",
                 "account balance", "password", "medical condition", "username"]


def _Texts(screen: Screen):
    for it in screen.items:
        t = it.VisibleText()
        if t:
            yield it, t


class Rule:

    @staticmethod
    def Forced(screen: Screen) -> set[int]:
        return {it.idx for it in screen.items if it.isPassword}


class PresidioBaseline:
    name = "Presidio"

    def __init__(self, threshold: float = 0.5):
        from presidio_analyzer import AnalyzerEngine
        self.engine = AnalyzerEngine()
        self.threshold = threshold

    def Predict(self, screen: Screen) -> set[int]:
        out = Rule.Forced(screen)
        for it, t in _Texts(screen):
            res = self.engine.analyze(text=t, language="en")
            if any(r.score >= self.threshold for r in res):
                out.add(it.idx)
        return out


class HFTokenClassBaseline:
    name = "PrivAuto model (ab-ai/pii_model)"

    def __init__(self, model: str = "ab-ai/pii_model", threshold: float = 0.5, device: int = -1):
        from transformers import pipeline
        self.pipe = pipeline("token-classification", model=model,
                             aggregation_strategy="simple", device=device,
                             model_kwargs={"use_safetensors": True})
        self.threshold = threshold

    def Predict(self, screen: Screen) -> set[int]:
        out = Rule.Forced(screen)
        items = list(_Texts(screen))
        results = self.pipe([t for _, t in items]) if items else []
        for (it, _), ents in zip(items, results):
            if any(e["score"] >= self.threshold and e.get("entity_group", "O") != "O" for e in ents):
                out.add(it.idx)
        return out


class GlinerBaseline:
    name = "GLiNER-PII-edge"

    def __init__(self, model: str = "knowledgator/gliner-pii-edge-v1.0", threshold: float = 0.5,
                 device: str | None = None):
        from gliner import GLiNER
        attempts = [
            (model, {}),
            (model, {"load_onnx_model": True, "load_tokenizer": True, "onnx_model_file": "model.onnx"}),
            ("urchade/gliner_multi_pii-v1", {}),
        ]
        errors = []
        self.model = None
        for name, kw in attempts:
            try:
                self.model = GLiNER.from_pretrained(name, **kw)
                if device and not kw:
                    self.model = self.model.to(device)
                self.loaded = name
                break
            except Exception as e:
                errors.append(f"{name}: {e}")
        if self.model is None:
            raise RuntimeError("; ".join(errors))
        print(f"gliner loaded: {self.loaded}", flush=True)
        self.threshold = threshold

    def Predict(self, screen: Screen) -> set[int]:
        out = Rule.Forced(screen)
        for it, t in _Texts(screen):
            ents = self.model.predict_entities(t, glinerLabels, threshold=self.threshold)
            if ents:
                out.add(it.idx)
        return out
