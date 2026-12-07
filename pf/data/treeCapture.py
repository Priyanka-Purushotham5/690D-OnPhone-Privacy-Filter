from __future__ import annotations

import json
import re
from pathlib import Path

from pf.data.serialize import Clean, ShortRole
from pf.schema import schema, Screen, UiItem

_prefix = re.compile(r"^.*?TreeInspector\s+\S+\s+[A-Z]\s?")
_preferredRoles = ("EditText", "TextView", "Button", "CheckBox", "ImageButton")


def ExtractJsonBlocks(logText: str) -> list[dict]:
    blocks, cur, inside = [], [], False
    for raw in logText.splitlines():
        line = _prefix.sub("", raw).rstrip()
        if "===== JSON START =====" in line:
            cur, inside = [], True
            continue
        if "===== JSON END =====" in line:
            if inside and cur:
                try:
                    blocks.append(json.loads("\n".join(cur)))
                except json.JSONDecodeError:
                    pass
            inside = False
            continue
        if inside:
            cur.append(line)
    return blocks


def _Clip(b: dict, w: int, h: int):
    l, t, r, bt = b.get("left", 0), b.get("top", 0), b.get("right", 0), b.get("bottom", 0)
    l, r = max(0, min(l, w)), max(0, min(r, w))
    t, bt = max(0, min(t, h)), max(0, min(bt, h))
    if r <= l or bt <= t:
        return None
    return (l, t, r, bt)


def _Overlap(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / area if area else 0.0


def _IsPassword(el: dict, rid: str) -> bool:
    if "password" in el:
        return bool(el["password"])
    return el.get("editable", False) and ("password" in rid.lower() or el.get("text") == "[PASSWORD]")


def CaptureToScreen(cap: dict, screenId: str, task: str = "",
                      screenSize=tuple(schema["screen_size_default"]),
                      keepOffscreen: bool = False) -> Screen:
    w, h = screenSize
    kept: list[UiItem] = []
    title = ""
    for el in cap.get("elements", []):
        role = ShortRole(el.get("class", ""))
        text = Clean(el.get("text", ""))
        desc = Clean(el.get("description", ""))
        hint = Clean(el.get("hint", ""))
        if role == "WebView":
            title = title or text
            continue
        if not (text or desc or hint):
            continue
        bounds = _Clip(el.get("bounds", {}), w, h)
        if bounds is None:
            if not keepOffscreen:
                continue
            bounds = (0, 0, 0, 0)
        rid = el.get("id", "").replace("\\/", "/").split(":id/")[-1]
        item = UiItem(idx=len(kept), role=role, text=text, contentDesc=desc, hint=hint,
                      resourceId=rid, bounds=bounds, parentIdx=el.get("parent"),
                      depth=int(el.get("depth", 0)), editable=bool(el.get("editable")),
                      clickable=bool(el.get("clickable")),
                      isPassword=_IsPassword(el, rid))
        dup = next((k for k in kept if k.VisibleText() == item.VisibleText()
                    and (_Overlap(k.bounds, item.bounds) > 0.5
                         or (k.bounds == item.bounds == (0, 0, 0, 0)
                             and abs(k.idx - len(kept)) <= 1))), None)
        if dup is not None:
            better = (item.role in _preferredRoles and dup.role not in _preferredRoles) or \
                     (item.resourceId and not dup.resourceId)
            if better:
                item.idx = dup.idx
                kept[kept.index(dup)] = item
            continue
        kept.append(item)
    return Screen(screenId=screenId, task=task or cap.get("task", ""), items=kept,
                  appPackage=cap.get("package", ""), screenTitle=title,
                  screenSize=screenSize)


def LoadCaptures(path: str | Path, prefix: str = "cap", task: str = "",
                  keepOffscreen: bool = False) -> list[Screen]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if text.lstrip().startswith("{"):
        caps = [json.loads(l) for l in text.splitlines() if l.strip()]
    else:
        caps = ExtractJsonBlocks(text)
    return [CaptureToScreen(c, f"{prefix}_{i:03d}", task=task, keepOffscreen=keepOffscreen)
            for i, c in enumerate(caps)]


_bounds = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")


def UiautomatorXmlToCapture(xmlText: str) -> dict:
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xmlText)
    elements, package = [], ""

    def Walk(node, parent, depth):
        nonlocal package
        if node.tag == "node":
            m = _bounds.match(node.get("bounds", ""))
            l, t, r, b = (int(x) for x in m.groups()) if m else (0, 0, 0, 0)
            package = package or node.get("package", "")
            elements.append({
                "text": node.get("text", ""), "description": node.get("content-desc", ""),
                "hint": node.get("hint", ""), "class": node.get("class", ""),
                "id": node.get("resource-id", ""),
                "clickable": node.get("clickable") == "true",
                "editable": node.get("class", "").endswith("EditText"),
                "password": node.get("password") == "true",
                "bounds": {"left": l, "top": t, "right": r, "bottom": b},
                "depth": depth,
            })
        for child in node:
            Walk(child, None, depth + (1 if node.tag == "node" else 0))

    Walk(root, None, 0)
    return {"package": package, "elements": elements}


def LoadUiautomatorXml(path: str | Path, screenId: str, task: str = "",
                         screenSize=tuple(schema["screen_size_default"])) -> Screen:
    cap = UiautomatorXmlToCapture(Path(path).read_text(encoding="utf-8", errors="replace"))
    return CaptureToScreen(cap, screenId, task=task, screenSize=screenSize)
