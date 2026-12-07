from __future__ import annotations

from pf.schema import Screen, UiItem

sep = " | "
maxFieldChars = 200


def Clean(text: str) -> str:
    return " ".join((text or "").split())[:maxFieldChars]


def ShortRole(clsName: str) -> str:
    return (clsName or "").rsplit(".", 1)[-1]


def _Siblings(screen: Screen, item: UiItem) -> tuple[UiItem | None, UiItem | None]:
    flat = all(it.parentIdx is None for it in screen.items)
    if flat:
        group = screen.items
    else:
        group = [it for it in screen.items if it.parentIdx == item.parentIdx]
    pos = next(i for i, it in enumerate(group) if it.idx == item.idx)
    prevIt = group[pos - 1] if pos > 0 else None
    nextIt = group[pos + 1] if pos + 1 < len(group) else None
    return prevIt, nextIt


def _AncestorText(screen: Screen, item: UiItem) -> str:
    byIdx = {it.idx: it for it in screen.items}
    seen = set()
    p = item.parentIdx
    while p is not None and p in byIdx and p not in seen:
        seen.add(p)
        t = Clean(byIdx[p].VisibleText())
        if t:
            return t
        p = byIdx[p].parentIdx
    return ""


def ItemSegments(screen: Screen, idx: int) -> tuple[str, str]:
    item = screen.Item(idx)
    segA = f"{ShortRole(item.role)}{sep}{Clean(item.VisibleText())}"
    prevIt, nextIt = _Siblings(screen, item)
    ctx = [
        _AncestorText(screen, item),
        Clean(prevIt.VisibleText()) if prevIt else "",
        Clean(nextIt.VisibleText()) if nextIt else "",
    ]
    return segA, sep.join(ctx)


def TaskInput(screen: Screen) -> str:
    return f"task: {Clean(screen.task)}"


def ScreenInput(screen: Screen) -> str:
    return f"app: {Clean(screen.appPackage)} screen: {Clean(screen.screenTitle)}"


def SerializeForTeacher(screen: Screen) -> str:
    lines = [
        f"[TASK] {Clean(screen.task)}",
        f"[APP] {Clean(screen.appPackage)} [SCREEN] {Clean(screen.screenTitle)}",
    ]
    for it in screen.items:
        parts = [f"[{it.idx}] {ShortRole(it.role)}", Clean(it.VisibleText())]
        if it.resourceId:
            parts.append(f"id: {Clean(it.resourceId)}")
        if it.parentIdx is not None:
            parts.append(f"parent: [{it.parentIdx}]")
        flags = [n for n, v in (("editable", it.editable), ("clickable", it.clickable),
                                ("password", it.isPassword)) if v]
        if flags:
            parts.append(",".join(flags))
        lines.append(sep.join(parts))
    return "\n".join(lines)
