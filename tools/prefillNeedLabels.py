import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pf.data.synthPii import typeToClass

rangeOf = lambda a, b: list(range(a, b + 1))
needByScreen = {
 "ac_2687_s11": [10], "ac_2687_s11_v0": [10],
 "ac_2847_s01": [0], "ac_2847_s02": [0],
 "ac_2928_s13": [10],
 "ac_2968_s03": [24, 26], "ac_2968_s03_v0": [24, 26],
 "ac_3068_s00": [0],
 "ac_3168_s01": [1, 7], "ac_3168_s05": [13, 23], "ac_3168_s05_v0": [13, 23],
 "ac_3308_s03": [5], "ac_3308_s06": [18], "ac_3308_s06_v0": [18],
 "ac_3348_s00": [9], "ac_3348_s01": [],
 "ac_3529_s01": [7], "ac_3529_s03": [],
 "ac_3629_s07": [1], "ac_3770_s04": [2],
 "ac_4712_s01": [5], "ac_4712_s01_v0": [5], "ac_4712_s05": [1], "ac_4712_s05_v0": [1],
 "ac_4833_s03": [32], "ac_4874_s06": [],
 "ac_5174_s00": [5, 14], "ac_5174_s03": [2],
 "ac_5515_s05": [], "ac_5515_s07": [18, 19],
 "ac_5575_s00": [3], "ac_5575_s01": [9],
 "ac_5615_s00": [15], "ac_5615_s01": [],
 "ac_5655_s01": [26], "ac_5655_s01_v0": [26], "ac_5655_s04": [28], "ac_5655_s04_v0": [28],
 "ac_6119_s06": [4], "ac_6119_s07": [],
 "ac_7180_s02": [5, 6], "ac_7180_s04": [65],
 "ac_7240_s06": [8],
 "ac_7300_s05": [4], "ac_7300_s07": [1, 3, 5, 7, 9, 16],
 "ac_7320_s01": [6], "ac_7320_s03": [2],
 "ac_7440_s00": [], "ac_7440_s03": [1], "ac_7440_s03_v0": [1],
 "ac_9002_s02": [10],
 "ac_9222_s01": [11], "ac_9222_s02": [],
 "ac_9342_s03": [8], "ac_9342_s09": [2, 4, 6], "ac_9342_s09_v0": [2, 4, 6],
 "ac_9362_s00": [12], "ac_9362_s00_v0": [12], "ac_9362_s01": rangeOf(28, 32), "ac_9362_s01_v0": rangeOf(28, 32),
 "ac_10668_s00": [48], "ac_10668_s02": [63, 64, 68],
 "ac_10868_s00": [26, 27, 28], "ac_10868_s00_v0": [26, 27, 28], "ac_10868_s01": [12, 13],
 "ac_12215_s06": [6], "ac_12215_s11": [13, 14],
 "ac_12637_s01": [1], "ac_12637_s01_v0": [1],
 "ac_12818_s02": [14], "ac_12818_s04": [18, 19],
 "ac_13138_s00": [12], "ac_13138_s06": [12],
 "ac_13158_s01": [11], "ac_13158_s03": [10], "ac_13158_s03_v0": [10],
 "ac_13298_s02": [],
 "ac_13378_s00": [11], "ac_13378_s02": [1], "ac_13378_s02_v0": [1],
 "ac_13661_s01": [12], "ac_13661_s03": [12],
 "ac_13921_s02": [1], "ac_13921_s05": [5],
 "ac_14062_s02": [], "ac_14062_s03": [7, 8],
 "ac_14344_s03": [17, 18], "ac_14344_s05": [6],
 "ac_14685_s01": [3], "ac_14685_s01_v0": [3], "ac_14685_s02": [],
 "ac_15006_s00": [14], "ac_15006_s00_v0": [14], "ac_15006_s01": [14, 16, 18], "ac_15006_s01_v0": [14, 16, 18],
 "ac_15067_s05": [], "ac_15067_s06": [],
 "ac_15248_s02": [], "ac_15248_s02_v0": [], "ac_15248_s05": [16, 17], "ac_15248_s05_v0": [16, 17],
 "ac_15429_s00": [5], "ac_15429_s12": [2],
 "ac_15730_s01": [5, 14], "ac_15730_s05": [4],
 "ac_15751_s04": [10],
 "ac_16092_s04": [3], "ac_16092_s05": [7],
 "ac_16332_s04": [], "ac_16332_s05": [],
 "ac_16956_s00": [16], "ac_16956_s00_v0": [16], "ac_16956_s01": [13], "ac_16956_s01_v0": [13],
 "ac_17561_s03": [11], "ac_17561_s03_v0": [11],
 "ac_18103_s00": [12], "ac_18103_s01": [],
 "ac_18543_s00": [32],
 "ac_18925_s00": [0], "ac_18925_s00_v0": [0], "ac_18925_s01": [0], "ac_18925_s01_v0": [0],
 "ac_19286_s00": [18, 19, 23, 24], "ac_19286_s04": [2, 3],
 "ac_19366_s01": [7], "ac_19366_s03": [1], "ac_19366_s03_v0": [1],
 "ac_19466_s00": [3],
 "ac_19827_s02": [12], "ac_19827_s02_v0": [12], "ac_19827_s04": [], "ac_19827_s04_v0": [],
 "ac_19928_s01": [2], "ac_19928_s05": [1],
 "ac_141_s05": [], "ac_141_s05_v0": [],
 "ac_422_s01": [3, 8], "ac_422_s03": [1, 3],
 "ac_884_s01": [8],
 "ac_1305_s03": [20, 21], "ac_1305_s04": [20, 21],
 "ac_1345_s00": [2],
 "ac_1885_s00": [], "ac_1885_s01": [25, 33],
 "ac_1965_s05": [11, 14, 17, 20, 23, 26],
 "ac_1985_s01": [], "ac_1985_s01_v0": [], "ac_1985_s02": [], "ac_1985_s02_v0": [],
 "ac_2125_s00": [5, 15], "ac_2125_s00_v0": [5, 15], "ac_2125_s01": [7],
 "ac_2386_s01": [59], "ac_2386_s01_v0": [59], "ac_2386_s04": [14, 16], "ac_2386_s04_v0": [14, 16],
 "ac_2728_s04": [43, 44, 46],
 "ac_2728_s06": [25, 26, 36, 37, 42, 43, 48, 49, 54, 55, 60, 61, 64, 65, 70, 71, 76, 77, 82, 83],
 "ac_2808_s01": [3], "ac_2808_s02": [2],
 "ac_3009_s00": [9], "ac_3009_s00_v0": [9], "ac_3009_s03": [11],
 "ac_3389_s07": [5], "ac_3389_s11": [7, 8, 9, 10],
 "ac_3409_s00": rangeOf(28, 37), "ac_3409_s00_v0": rangeOf(28, 37),
 "ac_3409_s02": [19, 24, 29, 34, 39], "ac_3409_s02_v0": [19, 24, 29, 34, 39],
 "ac_3470_s00": [27, 31], "ac_3470_s00_v0": [27, 31],
 "ac_5335_s10": [3, 7, 11, 15, 19, 22],
 "ac_5395_s01": [7, 9], "ac_5395_s01_v0": [7, 9], "ac_5395_s04": [6],
 "ac_5556_s02": [1], "ac_5556_s02_v0": [1],
 "ac_6140_s01": [9],
}
notSens = {
 "ac_3308_s06": [6], "ac_3308_s06_v0": [6],
 "ac_5515_s05": [8], "ac_5515_s07": [19], "ac_12818_s04": [19],
 "ac_15067_s05": [14, 16], "ac_15067_s06": [19],
 "ac_15248_s05": [3, 7, 13, 15], "ac_15248_s05_v0": [3, 7],
 "ac_19827_s04": [3],
}

screens = [json.loads(l) for l in open(sys.argv[1])]
mine = json.load(open(sys.argv[2]))
out = {"annotator": mine.get("annotator", ""), "labels": {}, "done": dict(mine["done"])}
missing = []
for s in screens:
    sid = s["screen_id"]
    if mine["done"].get(sid):
        out["labels"][sid] = mine["labels"][sid]; continue
    if sid not in needByScreen: missing.append(sid); continue
    t = {l["idx"]: l for l in s.get("labels") or []}
    syn = {sp["idx"]: sp for sp in s.get("synthetic_spans") or []}
    labs = []
    for it in s["items"]:
        l = t.get(it["idx"])
        sens = bool(it["is_password"]) or (bool(l["sensitive"]) if l else False)
        cat = (l["category"] if l and l["sensitive"] and l["category"] != "NONE" else None)
        if it["idx"] in syn and not sens:
            sens, cat = True, typeToClass.get(syn[it["idx"]]["type"], "IDENTIFIER")
        if it["idx"] in notSens.get(sid, []) and not it["is_password"]:
            sens = False
        cat = (cat or "IDENTIFIER") if sens else "NONE"
        need = it["idx"] in needByScreen[sid]
        labs.append({"idx": it["idx"], "sensitive": sens, "category": cat, "needed": need,
                     "teacher_sensitive": bool(l["sensitive"]) if l else None,
                     "teacher_needed": bool(l["needed"]) if l else None,
                     "prefill_sensitive": sens, "prefill_needed": need})
    out["labels"][sid] = labs
bad = [(k, i) for k, v in needByScreen.items() for i in v
       if k in out["labels"] and i >= len(out["labels"][k])]
print("missing:", missing, "bad idx:", bad, "screens:", len(out["labels"]))
json.dump(out, open(sys.argv[3], "w"))
