"""Render the picture track: Ken Burns + grade + transitions + MG scene + typed captions.
usage: python3 render.py [scale] [out_dir]   (scale 0.5 => preview)"""
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from timeline import CAPS, CAP_END, DUR, FPS, H, SHOTS, W, caption_chars

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
OUT = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(ROOT, "renders")
RW, RH = int(W * SCALE) // 2 * 2, int(H * SCALE) // 2 * 2
NFR = int(round(DUR * FPS))
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
TR = 8  # transition frames

_cache = {}


def img(n):
    if n not in _cache:
        _cache[n] = Image.open(f"{ROOT}/assets/img{n}.png").convert("RGB")
    return _cache[n]


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


MOTIONS = {  # (z0, z1, (cx0, cy0), (cx1, cy1)) normalised centre
    "in": (1.04, 1.16, (0.5, 0.5), (0.5, 0.47)),
    "inFast": (1.02, 1.28, (0.5, 0.5), (0.45, 0.42)),
    "inSlow": (1.0, 1.10, (0.5, 0.5), (0.5, 0.48)),
    "inShake": (1.06, 1.22, (0.5, 0.5), (0.5, 0.5)),
    "out": (1.20, 1.04, (0.5, 0.48), (0.5, 0.5)),
    "panL": (1.18, 1.20, (0.60, 0.5), (0.40, 0.5)),
    "panR": (1.18, 1.20, (0.40, 0.5), (0.60, 0.5)),
    "up": (1.16, 1.20, (0.5, 0.60), (0.5, 0.42)),
    "down": (1.25, 1.25, (0.5, 0.36), (0.5, 0.64)),
}


def kenburns(n, motion, p, extra_zoom=1.0, shake=0.0, t=0.0):
    src = img(n)
    sw, sh = src.size
    z0, z1, c0, c1 = MOTIONS[motion]
    e = ease(p) * 0.85 + p * 0.15
    z = (z0 + (z1 - z0) * e) * extra_zoom
    cx = c0[0] + (c1[0] - c0[0]) * e
    cy = c0[1] + (c1[1] - c0[1]) * e
    cw, ch = 1242 / z, 2208 / z
    x = cx * sw - cw / 2 + shake * math.sin(t * 61) * 9
    y = cy * sh - ch / 2 + shake * math.cos(t * 47) * 9
    x = min(max(x, 0), sw - cw)
    y = min(max(y, 0), sh - ch)
    return src.transform((RW, RH), Image.EXTENT, (x, y, x + cw, y + ch), Image.BILINEAR)


# ---------- grade ----------
_yy, _xx = np.mgrid[0:RH, 0:RW].astype(np.float32)
_r = np.sqrt(((_xx - RW / 2) / (RW / 2)) ** 2 + ((_yy - RH / 2) / (RH / 2)) ** 2)
VIGN = np.clip(1.0 - 0.42 * np.clip(_r - 0.45, 0, None) ** 1.6, 0.35, 1)[..., None]
_rng = np.random.default_rng(7)
GRAIN = [_rng.normal(0, 1, (RH, RW, 1)).astype(np.float32) for _ in range(6)]
LOOKS = {  # shadow tint, highlight tint, saturation, grain amount
    "now": ((0.00, 0.025, 0.04), (0.04, 0.02, -0.02), 0.88, 5),
    "warm": ((0.02, 0.01, -0.01), (0.06, 0.025, -0.04), 0.92, 5),
    "cold": ((-0.01, 0.03, 0.07), (0.0, 0.02, 0.04), 0.80, 5),
    "past": ((0.04, 0.02, -0.02), (0.08, 0.04, -0.06), 0.55, 11),
}


def grade(im, look, fi):
    a = np.asarray(im, dtype=np.float32) / 255.0
    sh, hi, sat, gr = LOOKS[look]
    lum = (a @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    a = lum + (a - lum) * sat
    a = a + (1 - lum) * np.array(sh, np.float32) + lum * np.array(hi, np.float32)
    a = np.clip(a, 0, 1)
    a = a * a * (3 - 2 * a) * 0.35 + a * 0.65  # gentle S-curve
    a = a * VIGN
    a = a * 255 + GRAIN[fi % 6] * gr
    if look == "past" and fi % 7 == 0:
        a = a * 0.96
    return np.clip(a, 0, 255).astype(np.uint8)


# ---------- motion-graphics scene ----------
def mg_frame(tl, dur):
    p = tl / dur
    s = SCALE
    base = Image.new("RGB", (RW, RH), (6, 12, 22))
    d = ImageDraw.Draw(base)
    step = int(60 * s)
    off = int(tl * 20 * s) % step
    for x in range(-step, RW + step, step):
        d.line([(x + off, 0), (x + off, RH)], fill=(14, 30, 48), width=1)
    for y in range(-step, RH + step, step):
        d.line([(0, y + off), (RW, y + off)], fill=(14, 30, 48), width=1)
    cx, cy = RW / 2, RH * 0.45
    ax, ay = 330 * s, 420 * s
    glow = Image.new("RGB", (RW, RH), (0, 0, 0))
    g = ImageDraw.Draw(glow)
    # skull + brain tissue
    g.ellipse((cx - ax - 22 * s, cy - ay - 22 * s, cx + ax + 22 * s, cy + ay + 22 * s), outline=(120, 220, 255), width=max(2, int(6 * s)))
    d.ellipse((cx - ax, cy - ay, cx + ax, cy + ay), fill=(150, 120, 125))
    # gyri wiggles
    for k in range(70):
        ang = k / 70 * 2 * math.pi
        r1 = 0.82 + 0.06 * math.sin(k * 3.1)
        x1, y1 = cx + ax * r1 * math.cos(ang), cy + ay * r1 * math.sin(ang)
        x2, y2 = cx + ax * 0.97 * math.cos(ang), cy + ay * 0.97 * math.sin(ang)
        d.line([(x1, y1), (x2, y2)], fill=(110, 85, 92), width=max(1, int(4 * s)))
    # growing ventricles (CSF)
    gr = 0.18 + 0.62 * ease_out(min(p * 1.4, 1))
    lob = []
    for side in (-1, 1):
        for front in (-1, 1):
            lx = cx + side * ax * 0.28 * gr / 0.8
            ly = cy + front * ay * 0.34 * gr / 0.8
            rx, ry = ax * 0.30 * gr / 0.8 + 4, ay * 0.30 * gr / 0.8 + 4
            lob.append((lx - rx, ly - ry, lx + rx, ly + ry))
    for b in lob:
        d.ellipse(b, fill=(30, 110, 190))
        g.ellipse(b, outline=(90, 200, 255), width=max(2, int(4 * s)))
    d.rectangle((cx - ax * 0.12 * gr / 0.8, cy - ay * 0.45 * gr / 0.8, cx + ax * 0.12 * gr / 0.8, cy + ay * 0.45 * gr / 0.8), fill=(30, 110, 190))
    # shimmering fluid particles
    rng = np.random.default_rng(3)
    for k in range(60):
        b = lob[k % 4]
        u, v = rng.random(), rng.random()
        px = b[0] + (b[2] - b[0]) * (0.2 + 0.6 * u)
        py = b[1] + (b[3] - b[1]) * ((v + tl * 0.25) % 1 * 0.6 + 0.2)
        rr = 3 * s
        d.ellipse((px - rr, py - rr, px + rr, py + rr), fill=(140, 220, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(10 * s))
    out = Image.fromarray(np.clip(np.asarray(base, np.int16) + np.asarray(glow, np.int16) * 2, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    # callouts
    f = ImageFont.truetype(FONT, int(40 * s))
    a1 = ease(p * 3 - 0.6)
    if a1 > 0:
        lx, ly = cx + ax * 0.45, cy - ay * 0.35
        ex, ey = lx + (RW * 0.92 - lx) * a1, ly - 220 * s * a1
        d.line([(lx, ly), (ex, ey), (ex - 10, ey)], fill=(120, 220, 255), width=max(2, int(4 * s)))
        d.ellipse((lx - 8 * s, ly - 8 * s, lx + 8 * s, ly + 8 * s), fill=(120, 220, 255))
        if a1 > 0.95:
            d.text((ex, ey - 50 * s), "CSF FLUID", font=f, fill=(170, 235, 255), anchor="rs")
    a2 = ease(p * 3 - 1.2)
    if a2 > 0:
        lx, ly = cx - ax * 0.9, cy + ay * 0.3
        ex, ey = lx + (RW * 0.06 - lx) * a2, ly + 260 * s * a2
        d.line([(lx, ly), (ex, ey)], fill=(255, 190, 170), width=max(2, int(4 * s)))
        d.ellipse((lx - 8 * s, ly - 8 * s, lx + 8 * s, ly + 8 * s), fill=(255, 190, 170))
        if a2 > 0.95:
            d.text((ex, ey + 50 * s), "BRAIN TISSUE", font=f, fill=(255, 205, 190), anchor="ls")
    # scan line
    sy = (tl * 0.9 % 1) * RH
    d.line([(0, sy), (RW, sy)], fill=(80, 170, 220), width=max(1, int(2 * s)))
    return out


# ---------- captions ----------
FN = ImageFont.truetype(FONT, int(84 * SCALE))
FE = ImageFont.truetype(FONT, int(112 * SCALE))


def draw_caption(im, ci, t):
    t0, parts = CAPS[ci]
    t_end = CAPS[ci + 1][0] - 0.05 if ci + 1 < len(CAPS) else CAP_END
    if t < t0 or t >= t_end:
        return
    events = caption_chars(ci)
    shown = sum(1 for te, _ in events if te <= t)
    fade = min(1.0, (t_end - t) / 0.12)
    # tokens: words with emphasis, laid out with wrapping
    words = []
    for txt, em in parts:
        for w in txt.split(" "):
            words.append((w, em))
    maxw = RW * 0.88
    space = 26 * SCALE
    lines, cur, curw = [], [], 0
    for w, em in words:
        f = FE if em else FN
        ww = f.getlength(w)
        if cur and curw + space + ww > maxw:
            lines.append((cur, curw))
            cur, curw = [], 0
        curw += (space if cur else 0) + ww
        cur.append((w, em, ww))
    lines.append((cur, curw))
    lh = 128 * SCALE
    y = RH * 0.70 - (len(lines) - 1) * lh / 2
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    shadow = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dl, ds = ImageDraw.Draw(layer), ImageDraw.Draw(shadow)
    k = 0
    cursor_xy = None
    for line, lw in lines:
        x = (RW - lw) / 2
        for w, em, ww in line:
            f = FE if em else FN
            vis = max(0, min(len(w), shown - k))
            k += len(w) + 1
            if vis:
                part = w[:vis]
                col = (255, 206, 40, 255) if em else (255, 255, 255, 255)
                dl.text((x, y), part, font=f, fill=col, anchor="ls", stroke_width=int(7 * SCALE), stroke_fill=(0, 0, 0, 255))
                ds.text((x + 6 * SCALE, y + 8 * SCALE), part, font=f, fill=(0, 0, 0, 170), anchor="ls")
                cursor_xy = (x + f.getlength(part) + 8 * SCALE, y, f)
            x += ww + space
        y += lh
    typing = shown < len(events)
    if cursor_xy and (typing or int(t * 3) % 2 == 0) and t - t0 < 1.4:
        cx, cy, f = cursor_xy
        dl.rectangle((cx, cy - f.size * 0.78, cx + 9 * SCALE, cy + 6 * SCALE), fill=(255, 206, 40, 255))
    shadow = shadow.filter(ImageFilter.GaussianBlur(6 * SCALE))
    base = im.convert("RGBA")
    base.alpha_composite(shadow)
    base.alpha_composite(layer)
    if fade < 1:
        base = Image.blend(im.convert("RGBA"), base, fade)
    im.paste(base.convert("RGB"))


# ---------- frame assembly ----------
def shot_at(t):
    for i, s in enumerate(SHOTS):
        if s[0] <= t < s[1]:
            return i
    return len(SHOTS) - 1


def raw_shot(i, t, fi, extra=1.0):
    s0, s1, n, motion, trans, look = SHOTS[i]
    p = (t - s0) / (s1 - s0)
    if n == "MG":
        im = mg_frame(t - s0, s1 - s0)
        if extra != 1.0:
            im = im.transform(im.size, Image.EXTENT, _zoom_box(extra), Image.BILINEAR)
    else:
        shake = 1.0 if motion == "inShake" and t - s0 < 1.2 else 0.0
        if trans == "flash" and t - s0 < 0.4:
            shake = max(shake, 1.0)
        im = kenburns(n, motion, p, extra, shake, t)
    return Image.fromarray(grade(im, look, fi))


def _zoom_box(z):
    cw, ch = RW / z, RH / z
    return ((RW - cw) / 2, (RH - ch) / 2, (RW + cw) / 2, (RH + ch) / 2)


def hblur(im, k=10):
    return im.resize((max(1, im.width // k), im.height), Image.BILINEAR).resize(im.size, Image.BILINEAR)


def frame(fi):
    t = fi / FPS
    i = shot_at(t)
    s0, s1, n, motion, trans, look = SHOTS[i]
    lf = int(round((t - s0) * FPS))
    if lf < TR and i > 0 and trans != "fadein":
        q = (lf + 1) / (TR + 1)
        if trans == "fade":
            prev = raw_shot(i - 1, t, fi)
            im = Image.blend(prev, raw_shot(i, t, fi), ease(q))
        elif trans == "whip":
            e = ease(q)
            prev = hblur(raw_shot(i - 1, t, fi), 14)
            cur = hblur(raw_shot(i, t, fi), int(2 + 12 * (1 - e)))
            im = Image.new("RGB", (RW, RH))
            off = int(RW * e)
            im.paste(prev, (-off, 0))
            im.paste(cur, (RW - off, 0))
        elif trans == "zoom":
            e = ease_out(q)
            cur = raw_shot(i, t, fi, extra=1.0 + 0.35 * (1 - e))
            big = cur.transform(cur.size, Image.EXTENT, _zoom_box(1.08), Image.BILINEAR)
            im = Image.blend(cur, big, 0.5 * (1 - e))
            if lf < 2:
                im = Image.blend(raw_shot(i - 1, t, fi, extra=1.3), im, 0.5 + 0.25 * lf)
        elif trans == "flash":
            cur = raw_shot(i, t, fi)
            white = Image.new("RGB", (RW, RH), (255, 250, 240))
            im = Image.blend(cur, white, max(0.0, 1 - q * 1.15))
        elif trans == "glitch":
            cur = raw_shot(i, t, fi)
            a = np.asarray(cur).copy()
            rng = np.random.default_rng(fi)
            sh = int((1 - q) * 40 * SCALE) + 1
            a[..., 0] = np.roll(a[..., 0], sh, axis=1)
            a[..., 2] = np.roll(a[..., 2], -sh, axis=1)
            for _ in range(6):
                y0 = rng.integers(0, RH - 40)
                hh = rng.integers(10, int(120 * SCALE) + 11)
                a[y0:y0 + hh] = np.roll(a[y0:y0 + hh], rng.integers(-60, 60), axis=1)
            im = Image.fromarray(a)
    else:
        im = raw_shot(i, t, fi)
    # fade in / out from black
    if t < 0.5:
        im = Image.blend(Image.new("RGB", im.size), im, ease(t / 0.5))
    if t > DUR - 0.7:
        im = Image.blend(im, Image.new("RGB", im.size), ease((t - (DUR - 0.7)) / 0.7))
    # light leak on warm/past shots
    if look in ("warm", "past"):
        a = np.asarray(im, np.float32)
        k = 0.10 + 0.06 * math.sin(t * 1.7)
        leak = np.clip(1 - _r * 0.9, 0, 1)[..., None] * np.array([255, 150, 60], np.float32) * k
        im = Image.fromarray(np.clip(a + leak * (_xx / RW)[..., None], 0, 255).astype(np.uint8))
    for ci in range(len(CAPS)):
        draw_caption(im, ci, t)
    return im


def worker(args):
    a, b, path = args
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{RW}x{RH}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "medium" if SCALE >= 1 else "veryfast", "-crf", "16" if SCALE >= 1 else "23", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for fi in range(a, b):
        p.stdin.write(frame(fi).tobytes())
    p.stdin.close()
    p.wait()
    return path


if __name__ == "__main__":
    if len(sys.argv) > 3:  # stills mode: render specific times to png
        for tt in sys.argv[3].split(","):
            frame(int(float(tt) * FPS)).save(f"{OUT}/still_{tt}.png")
        sys.exit()
    os.makedirs(OUT, exist_ok=True)
    nw = 4
    cuts = [NFR * k // nw for k in range(nw + 1)]
    jobs = [(cuts[k], cuts[k + 1], f"{OUT}/part{k}.mp4") for k in range(nw)]
    with Pool(nw) as pool:
        parts = pool.map(worker, jobs)
    with open(f"{OUT}/parts.txt", "w") as fh:
        for pth in parts:
            fh.write(f"file '{pth}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{OUT}/parts.txt", "-c", "copy", f"{OUT}/picture.mp4"], check=True)
    print("done", f"{OUT}/picture.mp4")
