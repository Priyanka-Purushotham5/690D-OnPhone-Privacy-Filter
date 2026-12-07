from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

head = re.compile(r"(\d+) items · (\d+) hidden · encoder (\d+) ms \((\d+) batches\) · "
                  r"screen layer (\d+) ms · total (\d+) ms")
item = re.compile(r"\[(\d+)\] (\S+) \| (.*)")
logPrefix = re.compile(r"^[VDIWEF]/PrivacyFilter\(\s*\d+\):\s?")


def Adb(*args: str, check: bool = False) -> str:
    r = subprocess.run(["adb", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        sys.exit(f"adb {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def Pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def Stats(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 2) if xs else None,
            "p50": Pct(xs, 0.5), "p90": Pct(xs, 0.9), "max": max(xs) if xs else None}


def ParseRuns(lines: list[str]) -> list[dict]:
    runs, cur = [], None
    for ln in lines:
        msg = logPrefix.sub("", ln).strip()
        if msg.startswith("Task:"):
            cur = {"task": msg[5:].strip(), "items": []}
            runs.append(cur)
            continue
        if cur is None:
            continue
        m = head.search(msg)
        if m:
            n, hid, enc, nb, sl, tot = map(int, m.groups())
            cur.update(n_items=n, hidden=hid, encoder_ms=enc, batches=nb, screen_layer_ms=sl, total_ms=tot)
            continue
        m = item.match(msg)
        if m:
            cur["items"].append({"idx": int(m.group(1)), "role": m.group(2), "text": m.group(3),
                                 "hidden": m.group(3) == "[HIDDEN]"})
    return [r for r in runs if "total_ms" in r]


def Meminfo(pkg: str) -> dict:
    out = Adb("shell", "dumpsys", "meminfo", pkg)
    res = {}
    for key, pat in {"total_pss_kb": r"TOTAL PSS:\s+(\d+)", "total_rss_kb": r"TOTAL RSS:\s+(\d+)",
                     "native_heap_kb": r"Native Heap:\s+(\d+)", "java_heap_kb": r"Java Heap:\s+(\d+)"}.items():
        m = re.search(pat, out)
        if m:
            res[key] = int(m.group(1))
    if "total_pss_kb" not in res:
        m = re.search(r"\n\s*TOTAL\s+(\d+)", out)
        if m:
            res["total_pss_kb"] = int(m.group(1))
    return res


def CpuSamples(pid: str, seconds: int, out: list[float], stop: threading.Event) -> None:
    while not stop.is_set():
        txt = Adb("shell", "top", "-b", "-n", "1", "-p", pid)
        for ln in txt.splitlines():
            parts = ln.split()
            if parts and parts[0] == pid:
                for i, p in enumerate(parts):
                    if p in ("S", "R", "D") and i + 1 < len(parts):
                        try:
                            out.append(float(parts[i + 1]))
                        except ValueError:
                            pass
                        break
        stop.wait(1.0)


def Battery(pkg: str) -> dict:
    uid = re.search(r"userId=(\d+)", Adb("shell", "dumpsys", "package", pkg))
    txt = Adb("shell", "dumpsys", "batterystats", "--charged", pkg)
    res = {"uid": int(uid.group(1)) if uid else None}
    m = re.search(r"Estimated power use \(mAh\):.*?Capacity: (\d+).*?Computed drain: ([\d.]+)", txt, re.S)
    if m:
        res["capacity_mah"], res["computed_drain_mah"] = int(m.group(1)), float(m.group(2))
    if uid:
        u = f"u0a{int(uid.group(1)) - 10000}"
        m = re.search(rf"UID {u}: ([\d.]+)", txt) or re.search(rf"Uid {u}: ([\d.]+)", txt)
        if m:
            res["app_mah"] = float(m.group(1))
    m = re.search(r"Total cpu time: u=(\S+) s=(\S+)", txt)
    if m:
        res["cpu_time_user"], res["cpu_time_system"] = m.group(1), m.group(2)
    return res


def Main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--seconds", type=int, default=90)
    ap.add_argument("--out", default="phone_results.json")
    ap.add_argument("--no-battery", action="store_true", dest="noBattery")
    a = ap.parse_args()

    if "device" not in Adb("get-state"):
        sys.exit("no phone found by adb")
    pid = Adb("shell", "pidof", a.package).strip().split(" ")[0]
    if not pid:
        sys.exit(f"{a.package} is not running")
    info = {"model": Adb("shell", "getprop", "ro.product.model").strip(),
            "soc": Adb("shell", "getprop", "ro.soc.model").strip(),
            "android": Adb("shell", "getprop", "ro.build.version.release").strip(),
            "package": a.package, "pid": pid}
    print(json.dumps(info))

    if not a.noBattery:
        Adb("shell", "dumpsys", "batterystats", "--reset")
        Adb("shell", "dumpsys", "battery", "unplug")
    Adb("logcat", "-c")
    memBefore = Meminfo(a.package)
    lines: list[str] = []
    proc = subprocess.Popen(["adb", "logcat", "-v", "brief", "PrivacyFilter:I", "*:S"],
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    reader = threading.Thread(target=lambda: lines.extend(iter(proc.stdout.readline, "")), daemon=True)
    reader.start()
    cpu: list[float] = []
    stop = threading.Event()
    sampler = threading.Thread(target=CpuSamples, args=(pid, a.seconds, cpu, stop), daemon=True)
    sampler.start()
    print(f"recording {a.seconds} s: scroll through Form Lab now")
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        time.sleep(5)
        print(f"  {int(time.time() - t0)} s, {sum(1 for x in lines if head.search(x))} filter runs")
    stop.set()
    proc.terminate()
    reader.join(timeout=2)
    memAfter = Meminfo(a.package)
    bat = {} if a.noBattery else Battery(a.package)
    if not a.noBattery:
        Adb("shell", "dumpsys", "battery", "reset")

    runs = ParseRuns(lines)
    cold = [r for r in runs if r["batches"] > 0]
    warm = [r for r in runs if r["batches"] == 0]
    res = {
        "device": info, "seconds": a.seconds, "n_runs": len(runs),
        "latency_ms": {
            "total_all": Stats([r["total_ms"] for r in runs]),
            "total_cold": Stats([r["total_ms"] for r in cold]),
            "total_cached": Stats([r["total_ms"] for r in warm]),
            "encoder_cold": Stats([r["encoder_ms"] for r in cold]),
            "screen_layer": Stats([r["screen_layer_ms"] for r in runs]),
            "ms_per_item_cold": Stats([r["encoder_ms"] / max(1, r["n_items"]) for r in cold]),
        },
        "throughput_screens_per_s": round(1000 / statistics.fmean([r["total_ms"] for r in runs]), 1) if runs else None,
        "memory_kb": {"before": memBefore, "after": memAfter},
        "cpu_percent": Stats(cpu),
        "battery": bat,
        "runs": runs,
    }
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=2))
    print(f"saved {a.out}")


if __name__ == "__main__":
    Main()
