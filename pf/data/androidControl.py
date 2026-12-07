from __future__ import annotations

import glob
import random
from typing import Iterator

from pf.data.serialize import Clean, ShortRole
from pf.schema import Screen, UiItem

appWindowType = 1


def _PickWindow(forest):
    wins = list(forest.windows)
    apps = [w for w in wins if getattr(w, "window_type", None) == appWindowType]
    pool = apps or wins
    return max(pool, key=lambda w: (len(w.tree.nodes), getattr(w, "layer", 0))) if pool else None


def ForestToScreen(forest, screenId: str, task: str, episodeId: str = "",
                     size=(1080, 2400)) -> Screen | None:
    win = _PickWindow(forest)
    if win is None:
        return None
    nodes = list(win.tree.nodes)
    byUid = {n.unique_id: n for n in nodes}
    parentUid = {}
    for n in nodes:
        for c in getattr(n, "child_ids", []):
            parentUid[c] = n.unique_id
    roots = [n for n in nodes if n.unique_id not in parentUid]
    order = []
    stack = list(reversed(roots))
    seen = set()
    while stack:
        n = stack.pop()
        if n.unique_id in seen:
            continue
        seen.add(n.unique_id)
        order.append(n)
        stack.extend(reversed([byUid[c] for c in getattr(n, "child_ids", []) if c in byUid]))

    items: list[UiItem] = []
    uidToIdx: dict[int, int] = {}
    pkg = ""
    for n in order:
        text, desc = Clean(getattr(n, "text", "")), Clean(getattr(n, "content_description", ""))
        hint = Clean(getattr(n, "hint_text", ""))
        if not (text or desc or hint) or not getattr(n, "is_visible_to_user", True):
            continue
        b = n.bounds_in_screen
        if b.right <= b.left or b.bottom <= b.top:
            continue
        p = parentUid.get(n.unique_id)
        while p is not None and p not in uidToIdx:
            p = parentUid.get(p)
        pkg = pkg or getattr(n, "package_name", "")
        rid = getattr(n, "view_id_resource_name", "") or ""
        it = UiItem(idx=len(items), role=ShortRole(getattr(n, "class_name", "")), text=text,
                    contentDesc=desc, hint=hint, resourceId=rid.split(":id/")[-1],
                    bounds=(b.left, b.top, b.right, b.bottom),
                    parentIdx=uidToIdx.get(p) if p is not None else None,
                    depth=int(getattr(n, "depth", 0)), editable=bool(getattr(n, "is_editable", False)),
                    clickable=bool(getattr(n, "is_clickable", False)),
                    isPassword=bool(getattr(n, "is_password", False)))
        uidToIdx[n.unique_id] = it.idx
        items.append(it)
    if not items:
        return None
    return Screen(screenId=screenId, task=task, items=items, episodeId=episodeId,
                  appPackage=pkg, screenTitle=Clean(getattr(win, "title", "")),
                  screenSize=size)


def LoadAndroidcontrol(tfrecordGlob: str, maxScreens: int, seed: int = 0,
                        perEpisode: int = 2) -> Iterator[Screen]:
    import tensorflow as tf
    from android_env.proto.a11y import android_accessibility_forest_pb2 as pb

    rng = random.Random(seed)
    files = sorted(glob.glob(tfrecordGlob))
    ds = tf.data.TFRecordDataset(files, compression_type="GZIP")
    n = 0
    for raw in ds:
        ex = tf.train.Example.FromString(raw.numpy())
        f = ex.features.feature
        ep = f["episode_id"].int64_list.value[0] if f["episode_id"].int64_list.value \
            else f["episode_id"].bytes_list.value[0].decode()
        goal = f["goal"].bytes_list.value[0].decode()
        trees = f["accessibility_trees"].bytes_list.value
        ws, hs = f["screenshot_widths"].int64_list.value, f["screenshot_heights"].int64_list.value
        steps = rng.sample(range(len(trees)), k=min(perEpisode, len(trees)))
        for k in sorted(steps):
            forest = pb.AndroidAccessibilityForest().FromString(trees[k])
            size = (ws[k], hs[k]) if k < len(ws) else (1080, 2400)
            s = ForestToScreen(forest, f"ac_{ep}_s{k:02d}", goal, str(ep), size)
            if s is not None:
                yield s
                n += 1
                if n >= maxScreens:
                    return
