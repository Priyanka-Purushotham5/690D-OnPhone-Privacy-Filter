from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pf.data.serialize import SerializeForTeacher
from pf.data.treeCapture import LoadUiautomatorXml
from pf.schema import repoRoot, WriteJsonl


def Adb(*args: str) -> str:
    return subprocess.run(["adb", *args], check=True, capture_output=True, text=True).stdout


def ScreenSize() -> tuple[int, int]:
    m = re.search(r"(\d+)x(\d+)", Adb("shell", "wm", "size"))
    return (int(m.group(1)), int(m.group(2))) if m else (1080, 2400)


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="")
    ap.add_argument("--name", default="emulator")
    ap.add_argument("--out", default=str(repoRoot / "data/captures"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    xmlPath = out / f"{a.name}.xml"
    Adb("shell", "uiautomator", "dump", "/sdcard/window_dump.xml")
    Adb("pull", "/sdcard/window_dump.xml", str(xmlPath))
    screen = LoadUiautomatorXml(xmlPath, a.name, task=a.task, screenSize=ScreenSize())
    WriteJsonl([screen], out / f"{a.name}.jsonl")
    print(f"{len(screen.items)} items kept from {xmlPath.name}")
    print(SerializeForTeacher(screen))


if __name__ == "__main__":
    Main()
