import glob
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .frozen_atlas import AUS, EXPRESSIONS

NAMES = {e.lower(): i for i, e in enumerate(EXPRESSIONS)}
NAMES.update({"angry": 0, "happiness": 3, "sadness": 5, "surprised": 6})


def read_clip(path):
    """Returns frame_idx [N], expression index [N], AUs [N, 17], VA [N, 2]; frames without a valid label are skipped."""
    frames, exps, aus, vas = [], [], [], []
    with open(path, encoding="utf-8") as f:
        header = json.loads(f.readline())
        cols = {f"AU{int(re.sub('[^0-9]', '', c))}": i for i, c in enumerate(header.get("__meta__", header)["au_cols"])}
        order = [cols[a] for a in AUS]
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            e, va, au = NAMES.get(str(r.get("expr", "")).strip().lower()), r.get("va"), r.get("au_mask")
            if e is None or not va or not au or not all(math.isfinite(x) for x in (*va, *au)):
                continue
            frames.append(r["frame_idx"])
            exps.append(e)
            vas.append(va)
            aus.append([au[i] for i in order])
    return (np.array(frames, np.int32), np.array(exps, np.int64), np.array(aus, np.float32).reshape(-1, len(AUS)),
            np.array(vas, np.float32).reshape(-1, 2))


def load_streams(labels_dir, cache, workers=16, limit=0):    
    if cache and os.path.exists(cache):
        z = np.load(cache)
        return z["e"], z["au"], z["va"], z["clip"]
    paths = sorted(glob.glob(os.path.join(labels_dir, "*.jsonl")))
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"no .jsonl files in {labels_dir}")
    with ProcessPoolExecutor(workers) as pool:
        clips = list(pool.map(read_clip, paths, chunksize=64))
    e, au, va = (np.concatenate([c[i] for c in clips]) for i in (1, 2, 3))
    clip = np.concatenate([np.full(len(c[1]), i, np.int32) for i, c in enumerate(clips)])
    au = au.astype(np.uint8)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        np.savez(cache, e=e, au=au, va=va, clip=clip)
    return e, au, va, clip
