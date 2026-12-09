"""Picture renderer. usage: python3 render.py stills t1,t2,...  |  python3 render.py full"""
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edl import CAPS, CLEAN_H, CYAN, DUR, FPS, GOLD, H, IMPACTS, RED, ROOT, SHOTS, TYPE_CPS, W, WHITE, WORK
from fx import (F_BLACK, F_MONO, back_out, bloom, chroma, clamp, dust, ease, ease_in, ease_out, embers, finish, grade, lerp,
                line, put_text, red_x, rrect, text_mask, text_width, blit_mask)
from gens import GENS

NFR = int(round(DUR * FPS))
TR = 7  # transition frames

MOTIONS = {  # z0, z1, (cx0,cy0), (cx1,cy1), rot0, rot1 (deg) — z is zoom into the clean 624x1110 window
    "in": (1.00, 1.10, (0.5, 0.5), (0.5, 0.48), 0, 0),
    "inFast": (1.00, 1.22, (0.5, 0.5), (0.5, 0.46), 0, 0),
    "inSlow": (1.00, 1.06, (0.5, 0.5), (0.5, 0.49), 0, 0),
    "inShake": (1.04, 1.14, (0.5, 0.5), (0.5, 0.47), 0, 0),
    "out": (1.14, 1.00, (0.5, 0.48), (0.5, 0.5), -1.0, 0),
    "panL": (1.12, 1.14, (0.62, 0.5), (0.38, 0.5), 0, 0),
    "panR": (1.12, 1.14, (0.38, 0.5), (0.62, 0.5), 0, 0),
    "hammer": (1.37, 1.41, (0.5, 0.366), (0.5, 0.355), 0, 0),
    "down": (1.10, 1.12, (0.5, 0.42), (0.5, 0.58), 0, 0),
}
_cache = {}


def frames(i):
    if i not in _cache:
        _cache[i] = np.load(f"{WORK}/shot{i:02d}.npy", mmap_mode="r")
    return _cache[i]


def vid(i, t, extra=1.0):
    """float RGB frame of video shot i at global time t (may run past its end for transitions)"""
    s0, s1, kind, p, _ = SHOTS[i]
    key, ss, speed, motion, look, xc = p
    fr = frames(i)
    li = min(len(fr) - 1, max(0, int(round((t - s0) * FPS))))
    src = fr[li]
    prog = clamp((t - s0) / (s1 - s0))
    z0, z1, c0, c1, r0, r1 = MOTIONS[motion]
    e = ease(prog) * 0.75 + prog * 0.25
    z = (z0 + (z1 - z0) * e) * extra
    cx = (c0[0] + (c1[0] - c0[0]) * e) + (xc - 0.5)
    cy = c0[1] + (c1[1] - c0[1]) * e
    rot = r0 + (r1 - r0) * e
    sh, sw = src.shape[:2]                 # 1110 x 720
    ch = sh / z
    cw = ch * 9 / 16
    x = clamp(cx * sw - cw / 2, 0, sw - cw)
    y = clamp(cy * sh - ch / 2, 0, sh - ch)
    s = W / cw
    M = np.float32([[s, 0, -x * s], [0, s, -y * s]])
    if motion in ("inShake", "hammer"):
        amp = 3.0
        M[0, 2] += amp * math.sin(t * 23) * s / 1.7
        M[1, 2] += amp * math.cos(t * 19) * s / 1.7
    if rot:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), rot, 1.0)
        M = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2].astype(np.float32)
    a = cv2.warpAffine(np.ascontiguousarray(src), M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    a = a.astype(np.float32) / 255.0
    # gentle sharpening after the upscale
    bl = cv2.GaussianBlur(a, (0, 0), 1.6)
    a = np.clip(a + (a - bl) * 0.55, 0, 1)
    a = grade(a, look)
    if look == "past":
        dust(a, t, gain=0.35)
    if look == "fire":
        embers(a, t, gain=0.8)
        a = bloom(a, 0.75, 0.5, 26)
    return a


def raw(i, t, extra=1.0):
    s0, s1, kind, p, _ = SHOTS[i]
    if kind == "gen":
        tl = clamp(t - s0, 0, s1 - s0 + 0.5)
        a = GENS[p[0]](tl, s1 - s0)
        return np.clip(a, 0, 1.5)
    return vid(i, t, extra)


def shot_at(t):
    for i, s in enumerate(SHOTS):
        if s[0] <= t < s[1]:
            return i
    return len(SHOTS) - 1


def hblur(a, k=12):
    return cv2.blur(a, (k * 2 + 1, 1))


# ---------------- captions & specials ----------------
def cap_alpha(t, t0, t1, fin=0.2, fout=0.18):
    if t < t0 or t > t1:
        return 0.0
    ai = ease_out((t - t0) / fin) if fin else 1.0
    ao = 1.0 if t1 >= DUR - 0.01 else ease((t1 - t) / fout)
    return min(ai, ao)


def typed_label(a, text, t, t0, t1, x, y, size, col, anchor="lm"):
    n = min(len(text), int((t - t0) * TYPE_CPS) + 1)
    if n <= 0:
        return a
    al = cap_alpha(t, t0, t1, 0.08, 0.2)
    full = text_width(text, size, F_MONO)
    lx = x if anchor == "lm" else x - full / 2
    bw = ease_out((t - t0) / 0.18)
    rrect(a, lx - 26, y - size * 0.85, lx - 26 + (full + 64) * bw, y + size * 0.85, (0.04, 0.045, 0.05), 0.72 * al, 10)
    rrect(a, lx - 26, y - size * 0.85, lx - 18, y + size * 0.85, GOLD, al, 3)
    put_text(a, text[:n], lx, y, size, col, font=F_MONO, anchor="lm", alpha=al, shadow=0.0)
    cur_on = n < len(text) or (t * 2.4) % 1 < 0.55
    if cur_on and al > 0.5:
        cw = text_width(text[:n], size, F_MONO) if n else 0
        rrect(a, lx + cw + 8, y - size * 0.42, lx + cw + 8 + size * 0.5, y + size * 0.42, col, 0.85 * al, 2)
    return a


def captions(a, t):
    for (t0, t1, style, text, x, y, size, col, ex) in CAPS:
        if not (t0 <= t <= t1):
            continue
        tl = t - t0
        if style == "type":
            typed_label(a, text, t, t0, t1, x, y, size, col, ex.get("anchor", "lm"))
        elif style == "pop":
            sc = back_out(clamp(tl / 0.28))
            al = cap_alpha(t, t0, t1, 0.12)
            put_text(a, text, x, y, size, col, alpha=al, scale=max(0.05, sc) * (1 + 0.05 * (1 - al)))
        elif style == "slide":
            e = ease_out(tl / 0.4)
            al = cap_alpha(t, t0, t1, 0.25)
            put_text(a, text, x, y + 70 * (1 - e), size, col, alpha=al)
            if text == "HOWRAH BRIDGE":
                bw = ease_out((tl - 0.15) / 0.45) * 520
                rrect(a, 540 - bw / 2, y + size * 0.62, 540 + bw / 2, y + size * 0.62 + 8, GOLD, al, 3)
        elif style == "mask":
            m = text_mask(text, size, F_BLACK).copy()
            p = ease_out(tl / 0.45)
            mw = m.shape[1]
            edge = int(mw * p)
            m[:, edge:] = 0
            al = cap_alpha(t, t0, t1, 0.0)
            blit_mask(a, m, x, y, col, al, glow=0.15 if col == GOLD else 0.0)
            if p < 1:
                ex_ = x - mw / 2 + edge
                rrect(a, ex_ - 5, y - size * 0.55, ex_ + 5, y + size * 0.55, GOLD, al, 2)
            if ex.get("line"):
                lw = ease_out((tl - 0.25) / 0.6) * 640
                rrect(a, 540 - lw / 2, y + size * 0.66, 540 + lw / 2, y + size * 0.66 + 7, GOLD, al, 3)
        elif style == "fade":
            al = cap_alpha(t, t0, t1, 0.45, 0.25)
            tr = int(lerp(26, 6, ease_out(tl / 1.2)))
            put_text(a, text, x, y, size, col, alpha=al, track=tr)
        elif style == "stamp":
            e = clamp(tl / 0.14)
            sc = lerp(2.3, 1.0, ease_in(e))
            al = clamp(tl / 0.06) * cap_alpha(t, t0, t1 + 0.0, 0.0, 0.12)
            put_text(a, text, x, y, size, col, alpha=al, scale=sc, rot=-6, glow=0.2)
            if ex.get("check") and tl > 0.1:
                cp = ease_out((tl - 0.1) / 0.2)
                w_ = text_width(text, size) * 0.5
                bx, by = x + w_ + 70, y - 10
                pts = [(bx - 40, by), (bx - 10, by + 34), (bx + 52, by - 48)]
                from fx import stroke_poly
                stroke_poly(a, pts, (0.35, 0.85, 0.45), w=18, prog=cp, alpha=al)
    return a


def specials(a, t):
    # hook: red stamp X over the bolt
    if 3.80 <= t < 4.60:
        tl = t - 3.80
        red_x(a, 540, 1160, 230, clamp(tl / 0.16), RED, 36, alpha=1 - clamp((t - 4.42) / 0.18))
    # 1943 slot roll
    if 13.66 <= t < 17.0:
        tl = t - 13.66
        al = cap_alpha(t, 13.66, 16.98, 0.15, 0.2)
        rrect(a, 150, 700, 930, 1000, (0.05, 0.05, 0.06), 0.55 * al, 18)
        digits = "1943"
        for k, dch in enumerate(digits):
            land = 0.55 + 0.17 * k
            p = clamp(tl / land)
            spins = 2 + k * 2
            v = int(dch) + spins * 10 * (1 - ease_out(p))
            dx = 540 + (k - 1.5) * 175
            if p >= 1:
                sc = 1 + 0.12 * math.exp(-(tl - land) * 12)
                put_text(a, dch, dx, 850, 250, GOLD if k >= 2 else WHITE, alpha=al, scale=sc, glow=0.2 if k >= 2 else 0)
            else:
                base = math.floor(v)
                fr_ = v - base
                for off, dd in ((0, base % 10), (1, (base + 1) % 10)):
                    yy = 850 + (fr_ - off) * 250
                    vis = 1 - abs(yy - 850) / 250
                    if vis > 0:
                        m = text_mask(str(dd), 250, F_BLACK)
                        m = cv2.blur(m, (1, 25))
                        blit_mask(a, m, dx, yy, WHITE, al * vis, shadow=0)
    # steel counter
    if 17.0 <= t < 20.04:
        tl = t - 17.0
        al = cap_alpha(t, 17.05, 20.0, 0.2, 0.2)
        p = clamp((t - 17.55) / (19.10 - 17.55))
        v = int(round(26500 * ease_out(p) / 10) * 10) if p < 1 else 26500
        sc = 1 + 0.1 * math.exp(-(t - 19.1) * 10) if t > 19.1 else 1.0
        put_text(a, f"{v:,}", 540, 1340, 190, GOLD, alpha=al, scale=sc, glow=0.15)
    # 457 m dimension line over the sunset span
    if 56.94 <= t < 61.26:
        tl = t - 56.94
        al = cap_alpha(t, 57.1, 61.2, 0.2, 0.2)
        lp = ease_out(clamp((tl - 0.3) / 0.9))
        y = 470
        x0, x1 = 110, 970
        xm = lerp(540, x0, lp), lerp(540, x1, lp)
        line(a, (xm[0], y), (xm[1], y), WHITE, 5, al)
        for xx in xm:
            line(a, (xx, y - 30), (xx, y + 30), WHITE, 5, al)
        if lp > 0.98:
            for xx, sg in ((x0, 1), (x1, -1)):
                line(a, (xx, y), (xx + sg * 30, y - 18), WHITE, 5, al)
                line(a, (xx, y), (xx + sg * 30, y + 18), WHITE, 5, al)
        p = clamp((t - 59.45) / 0.8)
        if p > 0:
            v = int(457 * ease_out(p))
            sc = 1 + 0.12 * math.exp(-(t - 60.25) * 10) if t > 60.25 else 1.0
            put_text(a, f"≈ {v} M", 540, 360, 140, GOLD, alpha=al * clamp(p * 4), scale=sc, glow=0.2)
    return a


# ---------------- frame assembly ----------------
def frame(fi):
    t = fi / FPS
    i = shot_at(t)
    s0, s1, kind, params, trans = SHOTS[i]
    lf = int(round((t - s0) * FPS))
    if lf < TR and i > 0 and trans != "fadein":
        q = (lf + 1) / (TR + 1)
        if trans == "whip":
            e = ease(q)
            prev, cur = hblur(raw(i - 1, t), 40), hblur(raw(i, t), int(4 + 36 * (1 - e)))
            off = int(W * e)
            a = np.zeros((H, W, 3), np.float32)
            a[:, :W - off] = prev[:, off:]
            a[:, W - off:] = cur[:, :off]
        elif trans == "zoom":
            e = ease_out(q)
            cur = raw(i, t, 1 + 0.35 * (1 - e)) if kind == "vid" else raw(i, t)
            a = cur if lf >= 2 else raw(i - 1, t) * 0.5 + cur * 0.5
            if lf < 4:
                big = cv2.warpAffine(a, cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.07), (W, H), borderMode=cv2.BORDER_REFLECT)
                a = a * 0.55 + big * 0.45
        elif trans == "flash":
            a = raw(i, t)
            a = a + (1 - a) * max(0.0, 1 - q * 1.25)
        elif trans == "glitch":
            a = raw(i, t) if lf > 1 else raw(i - 1, t)
            r = np.random.default_rng(fi)
            a = chroma(a, int((1 - q) * 30) + 2)
            for _ in range(7):
                y0 = int(r.integers(0, H - 60))
                hh = int(r.integers(8, 110))
                a[y0:y0 + hh] = np.roll(a[y0:y0 + hh], int(r.integers(-90, 90)), 1)
            if lf == 0:
                a *= 0.4
        elif trans == "paper":
            e = ease_out(q)
            prev, cur = raw(i - 1, t), raw(i, t)
            off = int(H * (1 - e))
            M = cv2.getRotationMatrix2D((W / 2, H), -5 * (1 - e), 1.0)
            M[1, 2] += off
            cw = cv2.warpAffine(cur, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
            mask = (cw[..., 0] >= 0).astype(np.float32)
            shm = cv2.GaussianBlur(np.roll(mask, -18, 0), (0, 0), 14)
            a = prev * (1 - 0.6 * shm)[..., None] * (1 - mask[..., None]) + np.clip(cw, 0, None) * mask[..., None]
        elif trans == "burn":
            cur, prev = raw(i, t), raw(i - 1, t)
            e = ease(q)
            a = prev * (1 - e) + cur * e
            a = a + np.array([1.0, 0.55, 0.15], np.float32) * math.sin(math.pi * q) * 0.6
        elif trans == "dissolve":
            e = ease(q)
            a = raw(i - 1, t) * (1 - e) + raw(i, t) * e
        else:  # hard cut with a small punch-in
            a = raw(i, t, 1 + 0.08 * (1 - ease_out(q))) if kind == "vid" else raw(i, t)
    else:
        a = raw(i, t)
    # impacts: shake + chroma
    for ti in IMPACTS:
        if ti <= t < ti + 0.35:
            k = 1 - (t - ti) / 0.35
            M = np.float32([[1, 0, 14 * k * math.sin(t * 91)], [0, 1, 14 * k * math.cos(t * 73)]])
            a = cv2.warpAffine(a, M, (W, H), borderMode=cv2.BORDER_REFLECT)
            a = chroma(a, int(7 * k))
    a = specials(a, t)
    a = captions(a, t)
    if t < 0.35:
        a = a * ease(t / 0.35)
    if t > DUR - 0.7:
        a = a * (1 - ease((t - (DUR - 0.7)) / 0.7))
    look = params[4] if kind == "vid" else "now"
    return finish(a, fi, 5.0 if look == "past" else 2.6)


def worker(job):
    a, b, path = job
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for fi in range(a, b):
        p.stdin.write(frame(fi).tobytes())
    p.stdin.close()
    p.wait()
    return path


if __name__ == "__main__":
    prev = f"{ROOT}/previews"
    os.makedirs(prev, exist_ok=True)
    if sys.argv[1] == "stills":
        for tt in sys.argv[2].split(","):
            Image.fromarray(frame(int(round(float(tt) * FPS)))).save(f"{prev}/s_{float(tt):05.2f}.jpg", quality=88)
        sys.exit()
    out = f"{WORK}/parts"
    os.makedirs(out, exist_ok=True)
    chunk = 45
    jobs = [(a, min(a + chunk, NFR), f"{out}/c{a:05d}.mp4") for a in range(0, NFR, chunk)]
    with Pool(4) as pool:
        parts = pool.map(worker, jobs, chunksize=1)
    with open(f"{out}/parts.txt", "w") as fh:
        for pth in parts:
            fh.write(f"file '{pth}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{out}/parts.txt", "-c", "copy",
                    f"{WORK}/picture.mp4"], check=True)
    print("done")
