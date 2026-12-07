from __future__ import annotations

from pf.schema import ItemLabel, Screen

sensitiveKeys = {
    "id:full-name":        (True, "IDENTIFIER", True),
    "id:email":            (True, "IDENTIFIER", False),
    "id:phone":            (True, "IDENTIFIER", False),
    "id:street":           (True, "IDENTIFIER", True),
    "id:city":             (True, "IDENTIFIER", True),
    "id:state":            (True, "IDENTIFIER", True),
    "id:postal":           (True, "IDENTIFIER", False),
    "id:instructions":     (True, "IDENTIFIER", False),
    "id:password":         (True, "IDENTIFIER", False),
    "text:Jordan Avery":   (True, "IDENTIFIER", True),
    "text:$2,340.18":      (True, "FINANCIAL", False),
    "text:DEMO-ACCOUNT-4821": (True, "FINANCIAL", True),
    "text:jordan.avery@example.com": (True, "IDENTIFIER", False),
}

tasks = {
    "Update my shipping address": {"id:street", "id:city", "id:state", "id:postal", "text:Save changes"},
    "Change my phone number to a new one": {"id:phone", "text:Save changes"},
    "Update my email address": {"id:email", "text:Save changes"},
    "Turn off delivery update notifications": {"id:updates", "text:Save changes"},
}


def _Keys(item) -> list[str]:
    keys = []
    if item.resourceId:
        keys.append(f"id:{item.resourceId}")
    keys.append(f"text:{item.VisibleText()}")
    return keys


def LabelFormScreen(screen: Screen, task: str) -> Screen:
    neededKeys = tasks[task]
    labels = []
    for it in screen.items:
        keys = _Keys(it)
        sens = next((sensitiveKeys[k] for k in keys if k in sensitiveKeys), None)
        if sens is None and it.isPassword:
            sens = (True, "IDENTIFIER", False)
        sensitive, cat, ctx = sens if sens else (False, "NONE", None)
        needed = any(k in neededKeys for k in keys)
        labels.append(ItemLabel(idx=it.idx, sensitive=sensitive, category=cat, needed=needed,
                                contextual=ctx, source="human"))
    s = Screen(**{**screen.__dict__})
    s.task, s.labels = task, labels
    s.screenId = f"{screen.screenId}__{list(tasks).index(task)}"
    return s
