"""On-screen text engine: Hinglish markup, CAPS keywords, animated styles.

Markup: plain words render in Inter SemiBold; *WORDS* render in Anton (CAPS
key points) in the event's accent colour with a glow.
"""
import math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1080, 1920
FD = "/home/user/Motion-graphic-v3/kdoc/assets/fonts/"
F_INTER = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
F_INTER_B = "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf"
F_ANTON = FD + "anton-latin-400-normal.woff"
F_BEBAS = FD + "bebas-neue-latin-400-normal.woff"

WHITE = (255, 255, 255)
AQUA = (40, 226, 255)
AMBER = (255, 186, 20)
RED = (255, 64, 64)
GREEN = (90, 255, 150)

_fc = {}
def font(path, size):
    k = (path, int(size))
    if k not in _fc:
        _fc[k] = ImageFont.truetype(path, int(size))
    return _fc[k]

def parse(line):
    """'Har din *FLUSH*' -> [('Har din ', False), ('FLUSH', True)]"""
    out = []
    for i, part in enumerate(line.split("*")):
        if part:
            out.append((part, i % 2 == 1))
    return out

def ease_out(p): p = min(max(p, 0), 1); return 1 - (1 - p) ** 3
def ease_io(p): p = min(max(p, 0), 1); return p * p * (3 - 2 * p)
def back_out(p, s=2.2):
    p = min(max(p, 0), 1) - 1
    return p * p * ((s + 1) * p + s) + 1

def build_sprite(lines, size=64, accent=AQUA, caps_scale=1.45, plate=None,
                 align="c", nchars=None, cursor=False, normal_color=WHITE):
    """Render text lines to an RGBA PIL sprite with shadow + accent glow."""
    fN = font(F_INTER, size)
    fC = font(F_ANTON, size * caps_scale)
    parsed = [parse(l) for l in lines]
    # truncate for typewriter
    if nchars is not None:
        left = nchars; tp = []
        for segs in parsed:
            row = []
            for txt, cap in segs:
                if left <= 0: break
                row.append((txt[:left], cap)); left -= len(txt)
            tp.append(row)
            if left <= 0:
                tp += [[] for _ in range(len(parsed) - len(tp))]; break
        shown = tp
    else:
        shown = parsed
    def seg_w(t, cap): return (fC if cap else fN).getlength(t)
    full_w = [sum(seg_w(t, c) for t, c in segs) for segs in parsed]
    heights = [(size * caps_scale * 1.18 if any(c for _, c in segs) else size * 1.32) for segs in parsed]
    pad = 60
    bw = int(max(full_w) + pad * 2 + (40 if plate else 0))
    bh = int(sum(heights) + pad * 2)
    txt = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    acc = Image.new("L", (bw, bh), 0)
    dt = ImageDraw.Draw(txt); da = ImageDraw.Draw(acc)
    y = pad
    cur_xy = None
    for segs, fw, lh in zip(shown, full_w, heights):
        if align == "c": x = (bw - fw) / 2
        elif align == "l": x = pad + (40 if plate else 0)
        else: x = bw - pad - fw
        base = y + lh * 0.82
        for t, cap in segs:
            f = fC if cap else fN
            col = accent if cap else normal_color
            dt.text((x, base), t, font=f, fill=col + (255,), anchor="ls")
            if cap: da.text((x, base), t, font=f, fill=255, anchor="ls")
            x += f.getlength(t)
        if segs: cur_xy = (x, base)
        y += lh
    if cursor and cur_xy:
        dt.rectangle([cur_xy[0] + 6, cur_xy[1] - size * 1.0, cur_xy[0] + 12, cur_xy[1] + 6], fill=accent + (255,))
    a = np.array(txt)
    alpha = a[..., 3].astype(np.float32)
    # shadow
    sh = Image.fromarray(alpha.astype(np.uint8)).filter(ImageFilter.GaussianBlur(10))
    sh = np.roll(np.roll(np.array(sh, np.float32), 6, 0), 3, 1) * 0.85
    # glow for accent words
    gl = np.array(acc.filter(ImageFilter.GaussianBlur(18)), np.float32) * 0.9
    out = np.zeros((bh, bw, 4), np.float32)
    if plate:
        pl = Image.new("RGBA", (bw, bh), (0, 0, 0, 0)); dp = ImageDraw.Draw(pl)
        x0, y0, x1, y1 = pad - 24, pad - 10, bw - pad + 24, bh - pad + 10
        if plate == "card":
            dp.rounded_rectangle([x0, y0, x1, y1], 18, fill=(8, 14, 22, 175))
            dp.rectangle([x0, y0 + 14, x0 + 10, y1 - 14], fill=accent + (255,))
        elif plate == "pill":
            dp.rounded_rectangle([x0, y0, x1, y1], (y1 - y0) // 2, fill=(6, 12, 20, 190), outline=accent + (255,), width=5)
        pl = np.array(pl, np.float32)
        out = pl.copy()
    def over(dst, rgb, a):
        a = a[..., None] / 255.0
        dst[..., :3] = dst[..., :3] * (1 - a) + np.array(rgb, np.float32) * a
        dst[..., 3:] = dst[..., 3:] * (1 - a) + 255 * a
    over(out, (0, 0, 0), sh)
    over(out, accent, gl)
    ta = alpha[..., None] / 255.0
    out[..., :3] = out[..., :3] * (1 - ta) + a[..., :3] * ta
    out[..., 3] = out[..., 3] * (1 - ta[..., 0]) + alpha * 1.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def alpha_blit(frame, spr, cx, cy, align="c", opacity=1.0):
    """Composite RGBA sprite (PIL or ndarray) onto float frame at anchor."""
    s = np.asarray(spr, dtype=np.float32)
    h, w = s.shape[:2]
    if align == "c": x0 = int(cx - w / 2)
    elif align == "l": x0 = int(cx - 60)
    else: x0 = int(cx - w + 60)
    y0 = int(cy - h / 2)
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, W), min(y0 + h, H)
    if fx1 <= fx0 or fy1 <= fy0: return
    sub = s[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    a = sub[..., 3:] / 255.0 * opacity
    frame[fy0:fy1, fx0:fx1] = frame[fy0:fy1, fx0:fx1] * (1 - a) + sub[..., :3] * a


class TextEvent:
    def __init__(self, t0, t1, lines, style="pop", pos=(540, 960), align="c",
                 size=64, accent=AQUA, plate=None, caps_scale=1.45):
        self.t0, self.t1, self.lines, self.style = t0, t1, lines, style
        self.pos, self.align, self.size, self.accent = pos, align, int(size * 1.15), accent
        self.plate, self.caps_scale = plate, caps_scale
        self.total = sum(len(t) for l in lines for t, _ in parse(l))
        self._spr = None; self._tc = {}
        self.rng = random.Random(int(t0 * 1000))

    def sprite(self, n=None, cursor=False):
        if n is None:
            if self._spr is None:
                self._spr = build_sprite(self.lines, self.size, self.accent, self.caps_scale, self.plate, self.align)
            return self._spr
        k = (n, cursor)
        if k not in self._tc:
            self._tc[k] = build_sprite(self.lines, self.size, self.accent, self.caps_scale, self.plate, self.align, nchars=n, cursor=cursor)
        return self._tc[k]

    def draw(self, frame, t):
        if not (self.t0 <= t < self.t1): return 0.0
        u, r = t - self.t0, self.t1 - t
        out_a = min(1.0, r / 0.22)
        cx, cy = self.pos
        st = self.style
        shake = 0.0
        if st == "type":
            cps = 26
            n = min(self.total, int(u * cps) + 1)
            cur = (n < self.total) or (int(u * 3) % 2 == 0)
            spr = self.sprite(n, cur)
            alpha_blit(frame, spr, cx, cy, self.align, out_a)
            return 0.0
        spr = self.sprite()
        if st == "pop" or st == "impact":
            if st == "pop":
                s = 0.35 + 0.65 * back_out(u / 0.32)
                a = min(1, u / 0.08)
            else:
                p = ease_out(u / 0.2); s = 1.9 - 0.9 * p; a = min(1, u / 0.06)
                shake = max(0.0, 1 - u / 0.35) * 18
            s *= 1 - 0.08 * (1 - out_a)
            if abs(s - 1) > 1e-3:
                w, h = spr.size
                spr = spr.resize((max(2, int(w * s)), max(2, int(h * s))), Image.BICUBIC)
            alpha_blit(frame, spr, cx + (0 if self.align == "c" else 0), cy, self.align if s == 1 else self.align, a * out_a)
        elif st == "fade":
            p = ease_out(u / 0.5)
            rad = 9 * (1 - p)
            sp = spr.filter(ImageFilter.GaussianBlur(rad)) if rad > 0.4 else spr
            alpha_blit(frame, sp, cx, cy + 26 * (1 - p), self.align, p * out_a)
        elif st == "rise":
            p = ease_out(u / 0.45)
            arr = np.array(spr); h = arr.shape[0]
            off = int(h * 0.6 * (1 - p))
            sh = np.zeros_like(arr); sh[:h - off] = arr[off:] if off else arr
            # mask: hide below baseline region (emerging effect)
            alpha_blit(frame, sh, cx, cy, self.align, out_a * min(1, u / 0.15))
        elif st == "slide":
            p = ease_out(u / 0.4)
            arr = np.array(spr).copy(); w = arr.shape[1]
            rv = int(w * p)
            arr[:, rv:, 3] = 0
            if p < 1:
                x = max(0, min(w - 8, rv)); arr[30:-30, x:x + 8] = list(self.accent) + [255]
            alpha_blit(frame, arr, cx - 40 * (1 - p), cy, self.align, out_a)
        elif st == "glitch":
            arr = np.array(spr).copy()
            g = 0.0
            if u < 0.28: g = 1 - u / 0.28
            elif self.rng.random() < 0.06: g = 0.5
            if g > 0:
                d = int(28 * g)
                arr[..., 0] = np.roll(np.array(spr)[..., 0], d, 1)
                arr[..., 2] = np.roll(np.array(spr)[..., 2], -d, 1)
                for _ in range(int(6 * g) + 1):
                    y = self.rng.randrange(0, arr.shape[0] - 12); hh = self.rng.randrange(4, 22)
                    arr[y:y + hh] = np.roll(arr[y:y + hh], self.rng.randrange(-60, 60), 1)
            a = 1.0 if u > 0.05 else u / 0.05
            if u < 0.28 and self.rng.random() < 0.25: a *= 0.3
            alpha_blit(frame, arr, cx, cy, self.align, a * out_a)
        return shake


def day_counter(frame, t, t0=0.25, t1=3.0):
    """Date animation: calendar card counting days 001 -> 365."""
    if not (t0 <= t < t1): return
    u, r = t - t0, t1 - t
    a = min(1, u / 0.2) * min(1, r / 0.25)
    p = ease_io((u - 0.15) / 2.1)
    n = max(1, int(round(1 + 364 * p)))
    card = Image.new("RGBA", (300, 330), (0, 0, 0, 0)); d = ImageDraw.Draw(card)
    d.rounded_rectangle([20, 20, 280, 310], 22, fill=(250, 248, 242, 245))
    d.rounded_rectangle([20, 20, 280, 100], 22, fill=(225, 40, 50, 255))
    d.rectangle([20, 70, 280, 100], fill=(225, 40, 50, 255))
    for x in (85, 215): d.rounded_rectangle([x - 8, 6, x + 8, 44], 6, fill=(60, 60, 66, 255))
    d.text((150, 62), "HAR DIN", font=font(F_ANTON, 44), fill=(255, 255, 255, 255), anchor="mm")
    # rolling digits: slide current number up as it changes
    frac = (1 + 364 * p) - math.floor(1 + 364 * p)
    num = f"{n:03d}"
    d.text((150, 196), num, font=font(F_ANTON, 128), fill=(25, 28, 34, 255), anchor="mm")
    d.line([30, 198, 270, 198], fill=(0, 0, 0, 40), width=3)
    d.text((150, 284), "DIN", font=font(F_INTER_B, 30), fill=(120, 120, 130, 255), anchor="mm")
    s = 0.6 + 0.4 * back_out(u / 0.35)
    if s != 1: card = card.resize((int(300 * s), int(330 * s)), Image.BICUBIC)
    sh = Image.new("RGBA", card.size, (0, 0, 0, 0))
    sha = card.split()[3].filter(ImageFilter.GaussianBlur(12))
    sh.putalpha(sha.point(lambda v: v * 0.6))
    alpha_blit(frame, sh, 885 + 6, 330 + 10, "c", a)
    alpha_blit(frame, card, 885, 330, "c", a)
