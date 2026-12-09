"""Shared toolkit: easing, paper-cut layers, grading, glow, animated text."""
import math
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edl import H, W

F_BLACK = "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf"
F_XB = "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBold.otf"
F_BOLD = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
F_MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-ExtraBold.ttf"


# ---------------- easing ----------------
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x ** 3


def back_out(x, s=1.9):
    x = clamp(x) - 1
    return x * x * ((s + 1) * x + s) + 1


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------- paper textures ----------------
def _paper_tex(seed):
    r = np.random.default_rng(seed)
    hw, hh = W // 2, H // 2
    fine = r.normal(0, 1, (hh, hw)).astype(np.float32)
    fib = cv2.blur(r.normal(0, 1, (hh, hw)).astype(np.float32), (15, 1))
    fib2 = cv2.blur(r.normal(0, 1, (hh, hw)).astype(np.float32), (1, 11))
    blot = cv2.GaussianBlur(r.normal(0, 1, (hh, hw)).astype(np.float32), (0, 0), 25)
    t = 0.30 * fine + 0.9 * fib + 0.6 * fib2 + 6.0 * blot
    t = (t - t.mean()) / (t.std() + 1e-6)
    t = cv2.resize(t, (W, H), interpolation=cv2.INTER_LINEAR)
    return (1.0 + 0.035 * t).astype(np.float32)


TEX = [_paper_tex(s) for s in (1, 2, 3)]


def paper_bg(color, tex=0):
    return np.asarray(color, np.float32)[None, None, :] * TEX[tex][..., None]


def vgrad(top, bottom, tex=0):
    k = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    g = np.asarray(top, np.float32) * (1 - k) + np.asarray(bottom, np.float32) * k
    return np.broadcast_to(g, (H, W, 3)) * TEX[tex][..., None]


def poly_mask(polys, shape=(H, W)):
    m = np.zeros(shape, np.uint8)
    pl = [np.round(np.asarray(p) * 16).astype(np.int32) for p in polys if len(p) >= 3]
    if pl:
        cv2.fillPoly(m, pl, 255, lineType=cv2.LINE_AA, shift=4)
    return m


def paper_layer(canvas, mask, color, depth=1.0, tex=1, shadow=0.42, edge=True, alpha=1.0, light=(-0.6, -1.0)):
    """Composite a cut-paper piece (mask uint8 HxW) with soft drop shadow onto float canvas in place."""
    if mask.max() == 0 or alpha <= 0:
        return canvas
    m = mask.astype(np.float32) / 255.0
    if depth > 0:
        sm = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), 1.2 + 2.2 * depth)
        dx, dy = -light[0] * 5 * depth / 4, -light[1] * 7 * depth / 4
        sm = cv2.warpAffine(sm, np.float32([[1, 0, dx], [0, 1, dy]]), (W // 4, H // 4))
        sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
        canvas *= (1 - shadow * alpha * sm * (1 - m))[..., None]
    col = np.asarray(color, np.float32)[None, None, :] * TEX[tex][..., None]
    if edge:
        er = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(np.float32) / 255.0
        rim = np.clip(m - er, 0, 1)
        col = col * (1 + 0.12 * rim[..., None])
    mm = (m * alpha)[..., None]
    canvas *= 1 - mm
    canvas += col * mm
    return canvas


def glow_add(canvas, src, sigma=18, gain=1.0):
    small = cv2.resize(src, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / 4)
    canvas += cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR) * gain
    return canvas


def bloom(a, thr=0.72, gain=0.45, sigma=22):
    return glow_add(a, np.clip(a - thr, 0, None), sigma, gain)


# ---------------- grading ----------------
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2)
VIGN = np.clip(1.0 - 0.42 * np.clip(RAD - 0.45, 0, None) ** 1.5, 0.35, 1)[..., None].astype(np.float32)
GRAIN = [np.random.default_rng(s).normal(0, 1, (H, W, 1)).astype(np.float32) for s in range(6)]

LOOKS = {  # shadow tint, highlight tint, saturation, contrast
    "now": ((-0.005, 0.012, 0.03), (0.035, 0.012, -0.03), 1.02, 0.26),
    "warm": ((0.01, 0.008, -0.005), (0.055, 0.022, -0.045), 0.98, 0.28),
    "gold": ((0.0, 0.0, 0.02), (0.07, 0.03, -0.05), 1.05, 0.30),
    "steel": ((-0.01, 0.01, 0.03), (0.03, 0.02, 0.0), 0.88, 0.34),
    "fire": ((0.0, 0.0, 0.03), (0.06, 0.02, -0.04), 1.0, 0.34),
    "past": ((0.05, 0.025, -0.02), (0.08, 0.04, -0.07), 0.55, 0.30),
    "blue": ((-0.01, 0.01, 0.04), (0.0, 0.02, 0.04), 0.95, 0.28),
}


def grade(a, look):
    sh, hi, sat, con = LOOKS[look]
    lum3 = (a @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    a = lum3 + (a - lum3) * sat
    a = a + (1 - lum3) * np.asarray(sh, np.float32) + lum3 * np.asarray(hi, np.float32)
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a) * con + a * (1 - con)


def finish(a, fi, grain=2.6):
    a = a * VIGN
    a = a + GRAIN[fi % 6] * (grain / 255.0)
    return np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)


def dust(a, t, n=60, seed=4, col=(1.0, 0.9, 0.75), gain=0.45):
    r = np.random.default_rng(seed)
    ov = np.zeros((H // 2, W // 2), np.float32)
    x0, y0 = r.random(n) * W / 2, r.random(n) * H / 2
    vx, vy = r.normal(6, 5, n), r.normal(-12, 6, n)
    sz, br = r.random(n) * 2.5 + 0.8, r.random(n) * 0.8 + 0.2
    for i in range(n):
        x = (x0[i] + vx[i] * t + 8 * math.sin(t * 0.9 + i)) % (W / 2)
        y = (y0[i] + vy[i] * t) % (H / 2)
        cv2.circle(ov, (int(x), int(y)), int(sz[i] + 0.5), float(br[i]), -1, cv2.LINE_AA)
    ov = cv2.resize(cv2.GaussianBlur(ov, (0, 0), 1.6), (W, H))
    a += ov[..., None] * np.asarray(col, np.float32) * gain
    return a


def embers(a, t, n=45, seed=9, gain=0.9, y0=H, rise=260):
    """rising orange sparks for the fire shots"""
    r = np.random.default_rng(seed)
    ov = np.zeros((H // 2, W // 2), np.float32)
    for i in range(n):
        ph = (r.random() + t * r.uniform(0.25, 0.6)) % 1.0
        x = (r.random() * W + 40 * math.sin(t * 2 + i)) / 2
        y = (y0 - ph * (y0 + 100) * r.uniform(0.6, 1.0)) / 2
        b = (1 - ph) * r.uniform(0.5, 1.0)
        cv2.circle(ov, (int(x), int(y)), int(r.uniform(1, 2.6)), float(b), -1, cv2.LINE_AA)
    ov = cv2.resize(cv2.GaussianBlur(ov, (0, 0), 1.2), (W, H))
    a += ov[..., None] * np.array([1.0, 0.55, 0.15], np.float32) * gain
    return a


def chroma(a, sh):
    if sh <= 0:
        return a
    a = a.copy()
    a[..., 0] = np.roll(a[..., 0], sh, 1)
    a[..., 2] = np.roll(a[..., 2], -sh, 1)
    return a


# ---------------- text ----------------
@lru_cache(maxsize=64)
def _font(path, size):
    return ImageFont.truetype(path, size)


@lru_cache(maxsize=512)
def text_mask(text, size, font=F_BLACK, track=0):
    """float32 mask (h, w) of text with padding; tracking in px between letters."""
    f = _font(font, size)
    pad = int(size * 0.35) + 4
    if track == 0:
        l, t, r, b = f.getbbox(text)
        w, h = r - l, b - t
        im = Image.new("L", (w + 2 * pad, int(size * 1.25) + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - l, pad), text, font=f, fill=255)
    else:
        widths = [f.getlength(c) for c in text]
        w = int(sum(widths) + track * (len(text) - 1))
        im = Image.new("L", (w + 2 * pad, int(size * 1.25) + 2 * pad), 0)
        d = ImageDraw.Draw(im)
        x = pad
        for c, cw in zip(text, widths):
            d.text((x, pad), c, font=f, fill=255)
            x += cw + track
    m = np.asarray(im, np.float32) / 255.0
    ys, xs = np.nonzero(m > 0.01)
    if len(ys) == 0:
        return np.zeros((2, 2), np.float32)
    # tight crop with even padding all round
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = m[y0:y1, x0:x1]
    return np.pad(m, ((pad, pad), (pad, pad)))


def text_width(text, size, font=F_BLACK, track=0):
    return text_mask(text, size, font, track).shape[1] - 2 * (int(size * 0.35) + 4)


def blit_mask(a, m, cx, cy, col, alpha=1.0, scale=1.0, rot=0.0, anchor="mm", shadow=0.6, glow=0.0, sh_off=(5, 8)):
    """Composite a float mask onto canvas a (float RGB) at (cx, cy) with optional transform + shadow."""
    if alpha <= 0.003 or scale <= 0.01:
        return a
    mh, mw = m.shape
    if scale != 1.0 or rot != 0.0:
        cs = abs(math.cos(math.radians(rot))) * scale
        sn = abs(math.sin(math.radians(rot))) * scale
        ow, oh = int(mw * cs + mh * sn) + 4, int(mw * sn + mh * cs) + 4
        M = cv2.getRotationMatrix2D((mw / 2, mh / 2), rot, scale)
        M[0, 2] += ow / 2 - mw / 2
        M[1, 2] += oh / 2 - mh / 2
        m = cv2.warpAffine(m, M, (ow, oh), flags=cv2.INTER_LINEAR)
        mh, mw = m.shape
    if anchor == "mm":
        x0, y0 = int(round(cx - mw / 2)), int(round(cy - mh / 2))
    elif anchor == "lm":
        pad = int(mh * 0.0)
        x0, y0 = int(round(cx)) - pad, int(round(cy - mh / 2))
    else:
        x0, y0 = int(cx), int(cy)
    # clip to frame
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + mw), min(H, y0 + mh)
    if ax0 >= ax1 or ay0 >= ay1:
        return a
    sub = m[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] * alpha
    reg = a[ay0:ay1, ax0:ax1]
    if shadow > 0:
        sb = cv2.GaussianBlur(sub, (0, 0), max(2.0, mh * 0.03))
        sb = np.roll(np.roll(sb, sh_off[1], 0), sh_off[0], 1)
        reg *= (1 - shadow * np.clip(sb * 1.2, 0, 1))[..., None]
    if glow > 0:
        gb = cv2.GaussianBlur(sub, (0, 0), max(4.0, mh * 0.08))
        reg += gb[..., None] * np.asarray(col, np.float32) * glow
    reg *= (1 - sub)[..., None]
    reg += sub[..., None] * np.asarray(col, np.float32)
    return a


def put_text(a, text, cx, cy, size, col, font=F_BLACK, alpha=1.0, scale=1.0, rot=0.0, anchor="mm", shadow=0.6, track=0, glow=0.0):
    return blit_mask(a, text_mask(text, size, font, track), cx, cy, col, alpha, scale, rot, anchor, shadow, glow)


def rrect(a, x0, y0, x1, y1, col, alpha, r=14):
    """translucent rounded rectangle"""
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    if x1 <= x0 or y1 <= y0:
        return a
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.rectangle(m, (r, 0), (x1 - x0 - r, y1 - y0), 1.0, -1)
    cv2.rectangle(m, (0, r), (x1 - x0, y1 - y0 - r), 1.0, -1)
    for cx, cy in ((r, r), (x1 - x0 - r, r), (r, y1 - y0 - r), (x1 - x0 - r, y1 - y0 - r)):
        cv2.circle(m, (cx, cy), r, 1.0, -1, cv2.LINE_AA)
    reg = a[y0:y1, x0:x1]
    reg *= (1 - m * alpha)[..., None]
    reg += (m * alpha)[..., None] * np.asarray(col, np.float32)
    return a


def line(a, p0, p1, col, w=4, alpha=1.0):
    ov = np.zeros((H, W), np.float32)
    cv2.line(ov, (int(p0[0] * 4), int(p0[1] * 4)), (int(p1[0] * 4), int(p1[1] * 4)), 1.0, w, cv2.LINE_AA, shift=2)
    ov *= alpha
    a *= (1 - ov)[..., None]
    a += ov[..., None] * np.asarray(col, np.float32)
    return a


def stroke_poly(a, pts, col, w=4, alpha=1.0, prog=1.0, closed=False, dash=0):
    """draw a polyline (optionally only first `prog` fraction of its length)"""
    pts = np.asarray(pts, np.float32)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    tot = seg.sum()
    if tot <= 0 or prog <= 0:
        return a
    lim = tot * clamp(prog)
    ov = np.zeros((H, W), np.float32)
    acc = 0.0
    for k in range(len(seg)):
        p0, p1 = pts[k], pts[k + 1]
        if acc >= lim:
            break
        if acc + seg[k] > lim:
            p1 = p0 + (p1 - p0) * (lim - acc) / seg[k]
        if dash:
            L = np.linalg.norm(p1 - p0)
            nd = max(1, int(L / dash))
            for j in range(0, nd, 2):
                q0 = p0 + (p1 - p0) * j / nd
                q1 = p0 + (p1 - p0) * min(1, (j + 1) / nd)
                cv2.line(ov, tuple((q0 * 4).astype(int)), tuple((q1 * 4).astype(int)), 1.0, w, cv2.LINE_AA, shift=2)
        else:
            cv2.line(ov, tuple((p0 * 4).astype(int)), tuple((p1 * 4).astype(int)), 1.0, w, cv2.LINE_AA, shift=2)
        acc += seg[k]
    ov *= alpha
    a *= (1 - ov)[..., None]
    a += ov[..., None] * np.asarray(col, np.float32)
    return a


def red_x(a, cx, cy, r, prog, col=(0.93, 0.22, 0.20), w=26, alpha=1.0):
    """hand-drawn style red cross: two strokes drawn in sequence"""
    p1 = clamp(prog * 2)
    p2 = clamp(prog * 2 - 1)
    ov = np.zeros((H, W), np.float32)
    for (x0, y0, x1, y1), p in (((cx - r, cy - r, cx + r, cy + r), p1), ((cx + r, cy - r, cx - r, cy + r), p2)):
        if p > 0:
            xe, ye = x0 + (x1 - x0) * ease_out(p), y0 + (y1 - y0) * ease_out(p)
            cv2.line(ov, (int(x0 * 4), int(y0 * 4)), (int(xe * 4), int(ye * 4)), 1.0, w, cv2.LINE_AA, shift=2)
    sb = cv2.GaussianBlur(ov, (0, 0), 6)
    a *= (1 - 0.5 * np.roll(np.roll(sb, 8, 0), 5, 1) * alpha)[..., None]
    ov *= alpha
    a *= (1 - ov)[..., None]
    a += ov[..., None] * np.asarray(col, np.float32)
    return a
