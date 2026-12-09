"""Decode only the trimmed part of each reference clip into a raw frame cache.

Crops to the watermark-free window (rows 0..CLEAN_H), drops the clip's audio,
re-times to 30 fps with frame blending (and slow motion where speed < 1).
"""
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edl import CLEAN_H, FPS, SHOTS, SRC_DIR, WORK

POST = 0.34   # extra output seconds after each shot for transitions

os.makedirs(WORK, exist_ok=True)


def clip_path(key):
    return glob.glob(SRC_DIR + key + "*.mp4")[0]


def cache_path(i):
    return f"{WORK}/shot{i:02d}.npy"


def prep(i):
    s0, s1, kind, p, _ = SHOTS[i]
    if kind != "vid":
        return
    key, ss, speed = p[0], p[1], p[2]
    n = int(round((s1 - s0 + POST) * FPS)) + 1
    src_len = (s1 - s0 + POST) * speed + 0.3
    vf = (f"crop=720:{CLEAN_H}:0:0,setpts=(PTS-STARTPTS)/{speed},"
          f"framerate=fps={FPS},format=rgb24")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{ss:.3f}", "-t", f"{src_len:.3f}", "-i", clip_path(key),
           "-an", "-vf", vf, "-frames:v", str(n), "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, CLEAN_H, 720, 3)
    if len(a) < n:  # hold last frame if the clip runs out
        a = np.concatenate([a, np.repeat(a[-1:], n - len(a), 0)])
    np.save(cache_path(i), a[:n])
    print(i, key, a.shape)


if __name__ == "__main__":
    for i in range(len(SHOTS)):
        prep(i)
