"""Shared toolkit: easing, paper-cut layers, grading, bloom, overlays."""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edl import H, W

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"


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


def back_out(x, s=1.70158):
    x = clamp(x) - 1
    return x * x * ((s + 1) * x + s) + 1


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------- textures ----------------
_rng = np.random.default_rng(5)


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


def rays_bg(color, t, n=14, strength=0.05, cx=W / 2, cy=H * 0.43, tex=0):
    """paper sunburst background"""
    yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32)
    ang = np.arctan2(yy * 4 - cy, xx * 4 - cx) + t * 0.15
    m = (np.sin(ang * n) > 0).astype(np.float32)
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 0.8), (W, H))
    base = paper_bg(color, tex)
    return base * (1 - strength * m[..., None])


# ---------------- polygons ----------------
def ellipse_pts(cx, cy, rx, ry, n=120, rot=0.0, wob=0.0, wf=7, seed=0, phase=0.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rng = np.random.default_rng(seed)
    jit = rng.normal(0, 1, n) * 0.004
    k = 1 + wob * np.sin(th * wf + phase) + jit
    x = rx * np.cos(th) * k
    y = ry * np.sin(th) * k
    c, s = math.cos(rot), math.sin(rot)
    return np.stack([cx + x * c - y * s, cy + x * s + y * c], 1)


def xform(pts, cx, cy, sc=1.0, rot=0.0, dx=0.0, dy=0.0):
    p = np.asarray(pts, np.float32) - [cx, cy]
    c, s = math.cos(rot), math.sin(rot)
    p = np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c], 1) * sc
    return p + [cx + dx, cy + dy]


def poly_mask(polys, shape=(H, W)):
    m = np.zeros(shape, np.uint8)
    pl = [np.round(np.asarray(p) * 16).astype(np.int32) for p in polys if len(p) >= 3]
    if pl:
        cv2.fillPoly(m, pl, 255, lineType=cv2.LINE_AA, shift=4)
    return m


def text_mask(text, size, cx, cy, font=FONT, anchor="mm", rot=0.0, sc=1.0):
    f = ImageFont.truetype(font, max(4, int(size * sc)))
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((cx, cy), text, font=f, fill=255, anchor=anchor)
    if rot:
        im = im.rotate(math.degrees(rot), center=(cx, cy), resample=Image.BICUBIC)
    return np.asarray(im)


# ---------------- paper layer compositing ----------------
def paper_layer(canvas, mask, color, depth=1.0, tex=1, shadow=0.42, edge=True, alpha=1.0, light=(-0.6, -1.0)):
    """Composite a cut-paper piece (mask uint8 HxW) onto float canvas in place."""
    if mask.max() == 0 or alpha <= 0:
        return canvas
    m = mask.astype(np.float32) / 255.0
    if depth > 0:
        sm = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), 1.2 + 2.2 * depth)
        dx, dy = -light[0] * 5 * depth / 4, -light[1] * 7 * depth / 4
        Mt = np.float32([[1, 0, dx], [0, 1, dy]])
        sm = cv2.warpAffine(sm, Mt, (W // 4, H // 4), borderMode=cv2.BORDER_CONSTANT)
        sm = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
        canvas *= (1 - shadow * alpha * sm * (1 - m))[..., None]
    col = np.asarray(color, np.float32)[None, None, :] * TEX[tex][..., None]
    if edge:
        er = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(np.float32) / 255.0
        rim = np.clip(m - er, 0, 1)
        col = col * (1 + 0.10 * rim[..., None])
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
    b = np.clip(a - thr, 0, None)
    return glow_add(a, b, sigma, gain)


# ---------------- grading ----------------
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD = np.sqrt(((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2)
VIGN = np.clip(1.0 - 0.38 * np.clip(RAD - 0.5, 0, None) ** 1.5, 0.4, 1)[..., None].astype(np.float32)
GRAIN = [np.random.default_rng(s).normal(0, 1, (H, W, 1)).astype(np.float32) for s in range(5)]

LOOKS = {  # shadow tint, highlight tint, saturation, contrast
    "now": ((0.00, 0.020, 0.035), (0.035, 0.015, -0.02), 0.90, 0.30),
    "warm": ((0.02, 0.01, -0.01), (0.06, 0.025, -0.04), 0.95, 0.28),
    "cold": ((-0.015, 0.025, 0.06), (0.0, 0.02, 0.04), 0.82, 0.38),
    "past": ((0.05, 0.025, -0.02), (0.08, 0.04, -0.07), 0.55, 0.30),
}


def grade(a, look):
    """a: float32 0..1 RGB"""
    sh, hi, sat, con = LOOKS[look]
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    lum3 = lum[..., None]
    a = lum3 + (a - lum3) * sat
    a = a + (1 - lum3) * np.asarray(sh, np.float32) + lum3 * np.asarray(hi, np.float32)
    a = np.clip(a, 0, 1)
    a = a * a * (3 - 2 * a) * con + a * (1 - con)
    return a


def finish(a, fi, grain=2.6):
    a = a * VIGN
    a = a + GRAIN[fi % 5] * (grain / 255.0)
    return np.clip(a * 255, 0, 255).astype(np.uint8)


# ---------------- overlays ----------------
def draw_brackets(a, col, margin=70, L=90, w=4, alpha=0.9):
    ov = np.zeros_like(a)
    c = tuple(float(x) for x in col)
    for (x, y, sx, sy) in ((margin, margin, 1, 1), (W - margin, margin, -1, 1), (margin, H - margin, 1, -1), (W - margin, H - margin, -1, -1)):
        cv2.line(ov, (x, y), (x + sx * L, y), c, w, cv2.LINE_AA)
        cv2.line(ov, (x, y), (x, y + sy * L), c, w, cv2.LINE_AA)
    a += ov * alpha
    return a


def put_text(a, text, xy, size, col, anchor="la", alpha=1.0, font=FONT):
    m = text_mask(text, size, xy[0], xy[1], font=font, anchor=anchor).astype(np.float32) / 255.0 * alpha
    a *= (1 - m)[..., None]
    a += m[..., None] * np.asarray(col, np.float32)
    return a


def dust(a, t, n=70, seed=4, col=(1.0, 0.92, 0.8), gain=0.5):
    r = np.random.default_rng(seed)
    ov = np.zeros((H // 2, W // 2), np.float32)
    x0 = r.random(n) * W / 2
    y0 = r.random(n) * H / 2
    vx = r.normal(6, 5, n)
    vy = r.normal(-10, 6, n)
    sz = r.random(n) * 2.5 + 0.8
    br = r.random(n) * 0.8 + 0.2
    for i in range(n):
        x = (x0[i] + vx[i] * t + 8 * math.sin(t * 0.9 + i)) % (W / 2)
        y = (y0[i] + vy[i] * t) % (H / 2)
        cv2.circle(ov, (int(x), int(y)), int(sz[i] + 0.5), float(br[i]), -1, cv2.LINE_AA)
    ov = cv2.GaussianBlur(ov, (0, 0), 1.6)
    ov = cv2.resize(ov, (W, H))
    a += ov[..., None] * np.asarray(col, np.float32) * gain
    return a
