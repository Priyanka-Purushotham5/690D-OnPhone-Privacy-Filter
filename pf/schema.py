from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

repoRoot = Path(__file__).resolve().parents[1]
schemaPath = repoRoot / "configs" / "schema.json"


def LoadSchema(path: str | Path = schemaPath) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


schema = LoadSchema()
classes: list[str] = schema["classes"]
classToId = {c: i for i, c in enumerate(classes)}


def SnakeKey(key: str) -> str:
    return re.sub(r"(?<!^)([A-Z])", lambda m: "_" + m.group(1).lower(), key)


def CamelKey(key: str) -> str:
    parts = key.split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def SnakeKeys(value):
    if isinstance(value, dict):
        return {SnakeKey(k): SnakeKeys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [SnakeKeys(v) for v in value]
    return value


def CamelKeys(value):
    if isinstance(value, dict):
        return {CamelKey(k): CamelKeys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [CamelKeys(v) for v in value]
    return value


@dataclass
class UiItem:
    idx: int
    role: str
    text: str = ""
    contentDesc: str = ""
    hint: str = ""
    resourceId: str = ""
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    parentIdx: int | None = None
    depth: int = 0
    editable: bool = False
    clickable: bool = False
    isPassword: bool = False

    def VisibleText(self) -> str:
        return self.text or self.contentDesc or self.hint


@dataclass
class ItemLabel:
    idx: int
    sensitive: bool
    category: str
    needed: bool
    pSensitive: float | None = None
    pNeeded: float | None = None
    contextual: bool | None = None
    source: str = "teacher"

    def __post_init__(self):
        if self.category not in classToId:
            raise ValueError(f"unknown category {self.category!r}")
        if self.category == "NONE" and self.sensitive:
            raise ValueError("category NONE requires sensitive=False")


@dataclass
class SyntheticSpan:
    idx: int
    type: str
    value: str
    format: str = "plain"


@dataclass
class Screen:
    screenId: str
    task: str
    items: list[UiItem]
    episodeId: str = ""
    appPackage: str = ""
    split: str = ""
    screenTitle: str = ""
    screenSize: tuple[int, int] = tuple(schema["screen_size_default"])
    labels: list[ItemLabel] = field(default_factory=list)
    syntheticSpans: list[SyntheticSpan] = field(default_factory=list)

    def Item(self, idx: int) -> UiItem:
        for it in self.items:
            if it.idx == idx:
                return it
        raise KeyError(idx)

    def LabelMap(self) -> dict[int, ItemLabel]:
        return {l.idx: l for l in self.labels}

    def ToDict(self) -> dict:
        d = asdict(self)
        d["screenSize"] = list(self.screenSize)
        for it in d["items"]:
            it["bounds"] = list(it["bounds"])
        return SnakeKeys(d)

    @classmethod
    def FromDict(cls, d: dict) -> "Screen":
        d = CamelKeys(d)
        items = [UiItem(**{**it, "bounds": tuple(it["bounds"])}) for it in d["items"]]
        labels = [ItemLabel(**l) for l in d.get("labels", [])]
        spans = [SyntheticSpan(**s) for s in d.get("syntheticSpans", [])]
        rest = {k: v for k, v in d.items() if k not in ("items", "labels", "syntheticSpans")}
        if "screenSize" in rest:
            rest["screenSize"] = tuple(rest["screenSize"])
        return cls(items=items, labels=labels, syntheticSpans=spans, **rest)


def WriteJsonl(screens: Iterable[Screen], path: str | Path) -> int:
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in screens:
            f.write(json.dumps(s.ToDict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def ReadJsonl(path: str | Path) -> Iterator[Screen]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield Screen.FromDict(json.loads(line))
