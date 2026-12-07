from __future__ import annotations

import hashlib

from pf.schema import Screen


def AppBucket(appPackage: str) -> float:
    h = hashlib.sha1(appPackage.encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def AssignSplit(appPackage: str, train: float = 0.8, val: float = 0.1) -> str:
    b = AppBucket(appPackage)
    if b < train:
        return "train"
    if b < train + val:
        return "val"
    return "test"


def SplitScreens(screens: list[Screen], train: float = 0.8, val: float = 0.1) -> list[Screen]:
    for s in screens:
        s.split = AssignSplit(s.appPackage, train, val)
    return screens
