import json
import math

import pytest

from pf.data.formLabels import LabelFormScreen
from pf.eval.metrics import Evaluate, ScreenCounts, Summarize
from pf.teacher.label import BuildPrompt, LabelScreens, ParseAndValidate, SoftProbs


def TestPromptContainsScreen(formScreen):
    s = LabelFormScreen(formScreen, "Update my shipping address")
    p = BuildPrompt(s)
    assert "[TASK] Update my shipping address" in p and p.count("{screen}") == 0


def TestParseAndValidate(formScreen):
    items = [{"idx": it.idx, "sensitive": False, "category": "NONE", "needed": False}
             for it in formScreen.items]
    items[0]["category"] = "BOGUS"
    labels = ParseAndValidate(formScreen, "noise " + json.dumps({"items": items}) + " end")
    assert len(labels) == len(formScreen.items) and labels[0].category == "NONE"
    with pytest.raises(ValueError):
        ParseAndValidate(formScreen, json.dumps({"items": items[:-1]}))


def TestSoftProbs():
    steps = [('{"items": [{"idx": 0, "sensitive": ', {}),
             ("true", {"true": math.log(0.8), "false": math.log(0.2)}),
             (', "category": "SOCIAL", "needed": ', {}),
             ("false", {"true": math.log(0.1), "false": math.log(0.9)})]
    p = SoftProbs(steps)
    assert abs(p[0]["sensitive"] - 0.8) < 1e-6 and abs(p[0]["needed"] - 0.1) < 1e-6


class FakeBackend:
    def __init__(self, failFirst=True):
        self.calls = 0
        self.failFirst = failFirst

    def Generate(self, prompts):
        self.calls += 1
        out = []
        for p in prompts:
            screenPart = p.rsplit("[TASK]", 1)[1]
            idxs = [int(l.split("]")[0][1:]) for l in screenPart.splitlines() if l.startswith("[") and l[1].isdigit()]
            items = [{"idx": i, "sensitive": False, "category": "NONE", "needed": False} for i in idxs]
            if self.failFirst and self.calls == 1:
                items = items[:-1]
            out.append((json.dumps({"items": items}), []))
        return out


def TestLabelScreensRetryAndCache(formScreen, tmp_path):
    s = LabelFormScreen(formScreen, "Update my shipping address")
    be = FakeBackend()
    res = LabelScreens([s], be, tmp_path / "c.jsonl")
    assert len(res) == 1 and be.calls == 2
    be2 = FakeBackend(failFirst=False)
    LabelScreens([s], be2, tmp_path / "c.jsonl")
    assert be2.calls == 0


def TestMetrics(formScreen):
    s = LabelFormScreen(formScreen, "Update my shipping address")
    should = {l.idx for l in s.labels if l.sensitive and not l.needed}
    needed = {l.idx for l in s.labels if l.needed}
    perfect = Evaluate([s], {s.screenId: should})
    assert perfect["leakage"] == 0 and perfect["over_redaction"] == 0 and perfect["f1"] == 1
    everything = Evaluate([s], {s.screenId: should | needed})
    assert everything["over_redaction"] == 1.0
    nothing = Summarize(ScreenCounts(s, set()))
    assert nothing["leakage"] == 1.0


def TestCacheInvalidatesOnChangedScreen(formScreen, tmp_path):
    import copy
    s = LabelFormScreen(formScreen, "Update my shipping address")
    LabelScreens([s], FakeBackend(failFirst=False), tmp_path / "c.jsonl")
    changed = copy.deepcopy(s)
    changed.items[0].text = "Something else"
    be = FakeBackend(failFirst=False)
    LabelScreens([changed], be, tmp_path / "c.jsonl")
    assert be.calls == 1
