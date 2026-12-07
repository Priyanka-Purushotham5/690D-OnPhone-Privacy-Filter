from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.serialize import Clean, ShortRole
from pf.data.treeCapture import LoadUiautomatorXml
from pf.runtime.litertFilter import LiteRTFilter
from pf.schema import repoRoot
from pf.tokenize import LoadTokenizer

placeholder = "[HIDDEN]"


def Adb(*args: str) -> str:
    import subprocess
    return subprocess.run(["adb", *args], check=True, capture_output=True, text=True).stdout


def Capture(name: str) -> Path:
    out = repoRoot / "data/captures"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.xml"
    Adb("shell", "uiautomator", "dump", "/sdcard/window_dump.xml")
    Adb("pull", "/sdcard/window_dump.xml", str(p))
    return p


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--models", default=str(repoRoot / "models"))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--vocab", default=str(repoRoot / "models/vocab.txt"))
    ap.add_argument("--prec", default="int8", choices=["fp32", "int8", "int4"])
    ap.add_argument("--xml", help="use a saved uiautomator XML instead of capturing")
    ap.add_argument("--name", default="demo")
    a = ap.parse_args()
    xml = Path(a.xml) if a.xml else Capture(a.name)
    screen = LoadUiautomatorXml(xml, a.name, task=a.task)
    tok = LoadTokenizer(a.vocab)
    f = LiteRTFilter(a.models, a.tag, tok, a.prec, "int8" if a.prec != "fp32" else "fp32")
    r = f.Run(screen)
    print(f"[TASK] {a.task}")
    print(f"{len(screen.items)} items · encoder {r['encoder_ms']:.0f} ms ({r['encoder_batches']} batches)"
          f" · screen layer {r['screen_layer_ms']:.0f} ms · model {a.prec}\n")
    print("What the cloud agent receives:")
    for it in screen.items:
        ps, pn = r["probs"].get(it.idx, (0.0, 0.0))
        hidden = it.idx in r["redacted"]
        text = placeholder if hidden else Clean(it.VisibleText())
        flag = "HIDE" if hidden else "keep"
        print(f"  {flag} [{it.idx:2d}] {ShortRole(it.role):11s} | {text[:70]:70s} "
              f"P(sens)={ps:.2f} P(need)={pn:.2f}")
    r2 = f.Run(screen)
    print(f"\nSame screen again (cached item vectors): encoder {r2['encoder_ms']:.0f} ms "
          f"({r2['encoder_batches']} batches) · total {r2['total_ms']:.0f} ms")


if __name__ == "__main__":
    Main()
