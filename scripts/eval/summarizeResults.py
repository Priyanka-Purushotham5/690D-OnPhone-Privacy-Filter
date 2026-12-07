from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pf.schema import repoRoot

cols = ["leakage", "leakage_contextual", "over_redaction", "precision", "recall", "f1"]


def Row(name, r):
    cells = [f"{r[c]:.3f}" if isinstance(r.get(c), float) else "-" for c in cols]
    ci = r.get("over_redaction_ci95")
    extra = f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
    return f"| {name} | " + " | ".join(cells) + f" |{extra}"


def Main():
    res = repoRoot / "results"
    print("| method | " + " | ".join(cols) + " | over-red. 95% CI")
    print("|---" * (len(cols) + 1) + "|")
    for p in sorted(res.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "results" in d:
            for k, r in d["results"].items():
                print(Row(f"{p.stem}: {k}", r))
        elif "leakage" in d:
            print(Row(p.stem, d))
        else:
            for k, r in d.items():
                if isinstance(r, dict) and "leakage" in r:
                    print(Row(f"{p.stem}: {k}", r))


if __name__ == "__main__":
    Main()
