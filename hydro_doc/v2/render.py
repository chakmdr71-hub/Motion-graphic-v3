"""v2 renderer. usage: python3 render.py full|stills <t1,t2,...>"""
import math
import os
import subprocess
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edl import CAPS, DUR, FPS, H, IMPACTS, SHOTS, W, cap_end, caption_chars
from fxlib import (FONT, RAD, ROOT, back_out, bloom, clamp, draw_brackets, dust, ease, ease_out, ellipse_pts, finish, grade,
                   lerp, paper_layer, poly_mask, put_text, text_mask, xform)
from gens import GENS, load_img

NFR = int(round(DUR * FPS))
TR = 7

MOTIONS = {  # z0, z1, (cx0,cy0), (cx1,cy1), rot0, rot1 (deg)
    "in": (1.04, 1.17, (0.5, 0.5), (0.5, 0.47), 0, 0),
    "inFast": (1.02, 1.35, (0.5, 0.5), (0.47, 0.44), 0, 0),
    "inSlow": (1.0, 1.10, (0.5, 0.5), (0.5, 0.48), 0, 0),
    "inShake": (1.08, 1.30, (0.5, 0.48), (0.5, 0.45), 0, 0),
    "out": (1.22, 1.04, (0.5, 0.48), (0.5, 0.5), -1.5, 0),
    "panL": (1.20, 1.22, (0.60, 0.5), (0.40, 0.5), 0, 0),
    "panR": (1.20, 1.22, (0.40, 0.5), (0.60, 0.5), 0, 0),
    "down": (1.28, 1.28, (0.5, 0.36), (0.5, 0.64), 0, 0),
}


def kb_params(motion, p):
    z0, z1, c0, c1, r0, r1 = MOTIONS[motion]
    e = ease(p) * 0.8 + p * 0.2
    return z0 + (z1 - z0) * e, c0[0] + (c1[0] - c0[0]) * e, c0[1] + (c1[1] - c0[1]) * e, math.radians(r0 + (r1 - r0) * e)


def kb_matrix(n, motion, p, extra=1.0):
    src = load_img(n)
    sh, sw = src.shape[:2]
    z, cx, cy, rot = kb_params(motion, p)
    z *= extra
    cw = sw / z
    ch = cw * 16 / 9
    if ch > sh:
        ch = sh / z
        cw = ch * 9 / 16
    x = clamp(cx * sw - cw / 2, 0, sw - cw)
    y = clamp(cy * sh - ch / 2, 0, sh - ch)
    s = W / cw
    M = np.float32([[s, 0, -x * s], [0, s, -y * s]])
    if rot:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), math.degrees(rot), 1.0)
        M = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2].astype(np.float32)
    return M, src


def src_to_screen(M, u, v, src):
    sh, sw = src.shape[:2]
    return M @ np.array([u * sw, v * sh, 1.0])


# ---------------- image shot fx ----------------
def shot_image(i, t, extra=1.0):
    s0, s1, kind, (n, motion, look, fx), trans = SHOTS[i]
    tl, d = t - s0, s1 - s0
    p = tl / d
    M, src = kb_matrix(n, motion, p, extra)
    if "weak" in fx:  # unsteady sway
        R = cv2.getRotationMatrix2D((W / 2, H * 0.3), 1.3 * math.sin(tl * 6.5), 1.0)
        M = (np.vstack([R, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]))[:2].astype(np.float32)
    if motion == "inShake" and tl < 0.6:
        amp = 14 * (1 - tl / 0.6)
        M = M.copy()
        M[0, 2] += amp * math.sin(tl * 95)
        M[1, 2] += amp * math.cos(tl * 77)
    a = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    if "liquid" in fx or "warp" in fx:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        if "liquid" in fx:
            dx = 4 * np.sin(yy / 26 + tl * 3.2) + 3 * np.sin(xx / 41 - tl * 2.1)
            dy = 4 * np.cos(xx / 29 + tl * 2.7) + 2 * np.sin(yy / 53 + tl * 1.7)
        else:
            cx, cy = W / 2, H * 0.45
            r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) + 1e-3
            ph = (tl * 1.6) % 1.0
            R = ph * 900
            band = np.exp(-((r - R) / 60) ** 2) * (1 - ph) * 28
            dx = -(xx - cx) / r * band
            dy = -(yy - cy) / r * band
        a = cv2.remap(a, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    a = grade(a, look)
    if "warp" in fx:
        ph = (tl * 1.6) % 1.0
        a *= 1 + (0.18 * (1 - ph) ** 3) * np.array([1.0, -0.4, -0.5], np.float32)
    if "dust" in fx:
        dust(a, t, gain=0.35)
    if "hud" in fx:
        col = np.array([0.35, 0.85, 1.0], np.float32)
        draw_brackets(a, col, 70, 90, 4, 0.9)
        sy = int((tl / d * 1.4 % 1) * H)
        band = np.exp(-((np.arange(H) - sy) / 30.0) ** 2)[:, None, None].astype(np.float32)
        a += band * col * 0.18
        cv2.line(a, (60, sy), (W - 60, sy), tuple(float(c) for c in col), 2, cv2.LINE_AA)
        put_text(a, "AX T2  SL 5.0", (95, 120), 32, tuple(col), alpha=0.85)
        put_text(a, f"IMG {12 + int(tl * 9):02d}/40", (W - 95, 120), 32, tuple(col), anchor="ra", alpha=0.85)
        cx, cy = W // 2, int(H * 0.45)
        cv2.circle(a, (cx, cy), 26, tuple(float(c) for c in col), 2, cv2.LINE_AA)
        cv2.line(a, (cx - 45, cy), (cx + 45, cy), tuple(float(c) for c in col), 2, cv2.LINE_AA)
        cv2.line(a, (cx, cy - 45), (cx, cy + 45), tuple(float(c) for c in col), 2, cv2.LINE_AA)
    if "ring" in fx:
        c = src_to_screen(M, 0.548, 0.424, src)
        sc = M[0, 0] * src.shape[1] / 768
        prog = ease_out(clamp((tl - 0.2) / 0.7))
        cv2.ellipse(a, (int(c[0]), int(c[1])), (int(160 * sc), int(285 * sc)), 0, -90, -90 + 360 * prog, (1.0, 0.25, 0.2), 6, cv2.LINE_AA)
        if prog >= 1:
            tx, ty = int(c[0] + 150 * sc), int(c[1] - 300 * sc)
            cv2.line(a, (int(c[0] + 100 * sc), int(c[1] - 225 * sc)), (tx, ty), (1.0, 0.25, 0.2), 4, cv2.LINE_AA)
            put_text(a, "TARAL", (tx + 10, ty - 10), 54, (1.0, 0.35, 0.3), anchor="lb")
    if "tags" in fx:
        for k, (u, v, txt, col) in enumerate(((0.27, 0.315, "NORMAL", (0.2, 0.6, 0.3)), (0.73, 0.315, "USKA DIMAAG", (0.8, 0.2, 0.15)))):
            q = back_out(clamp((tl - 0.12 - 0.25 * k) / 0.35))
            if q <= 0:
                continue
            c = src_to_screen(M, u, v, src)
            x, y = c[0], c[1] - 40 + (1 - q) * -300
            tw = 30 * len(txt) + 60
            tag = [xform(np.array([[-tw / 2, -44], [tw / 2, -44], [tw / 2, 44], [-tw / 2, 44]], np.float32), 0, 0, 1, math.radians(-3 + 6 * k), x, y)]
            paper_layer(a, poly_mask(tag), (0.98, 0.95, 0.88), depth=2, tex=0)
            paper_layer(a, text_mask(txt, 50, x, y, rot=math.radians(3 - 6 * k)), col, depth=0, tex=1, edge=False)
    if "stamp" in fx:
        st = 0.34
        if tl > st:
            q = clamp((tl - st) / 0.12)
            sc = lerp(1.8, 1.0, ease_out(q))
            m = text_mask("SARKARI KARMACHARI", 58, W * 0.5, H * 0.30, rot=math.radians(10), sc=sc).astype(np.float32) / 255
            box = np.zeros((H, W), np.uint8)
            bw, bh = int(330 * sc), int(55 * sc)
            pts = cv2.boxPoints(((W * 0.5, H * 0.30), (2 * bw + 40, 2 * bh + 40), -10)).astype(np.int32)
            cv2.polylines(box, [pts], True, 255, int(10 * sc), cv2.LINE_AA)
            m = np.maximum(m, box.astype(np.float32) / 255)
            ink = (np.random.default_rng(3).random((H // 4, W // 4)) > 0.18).astype(np.float32)
            ink = cv2.resize(cv2.GaussianBlur(ink, (0, 0), 0.7), (W, H))
            m = m * ink * q * 0.9
            a *= (1 - m)[..., None]
            a += m[..., None] * np.array([0.82, 0.12, 0.12], np.float32)
    if "burn" in fx:
        fl = 0.85 + 0.15 * math.sin(tl * 40) * math.sin(tl * 13)
        leak = np.clip(1 - np.abs((np.arange(W)[None, :] / W) - (0.1 + 0.15 * math.sin(tl * 1.3))) * 3, 0, 1).astype(np.float32)
        a += (leak[..., None] * np.array([0.55, 0.25, 0.05], np.float32)) * 0.45
        a *= fl
        r = np.random.default_rng(int(t * 30))
        for _ in range(3):
            x = int(r.random() * W)
            cv2.line(a, (x, 0), (x + int(r.normal(0, 8)), H), (0.85, 0.8, 0.7), 1, cv2.LINE_AA)
    if "sweep" in fx:
        k = (tl / d) * 1.6 - 0.3
        yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32)
        streak = np.exp(-(((xx * 4 + yy * 4 * 0.5) / (W + H * 0.5) - k) / 0.05) ** 2)
        a += cv2.resize(streak, (W, H))[..., None] * np.array([0.5, 0.8, 1.0], np.float32) * 0.5
        bloom(a, 0.55, 0.8, 26)
    if "scanpulse" in fx:
        k = (tl * 0.9) % 1
        band = np.exp(-((np.arange(H) / H - k) / 0.05) ** 2)[:, None, None].astype(np.float32)
        a += band * np.array([0.35, 0.6, 1.0], np.float32) * 0.22
        a *= 1 + 0.06 * (math.sin(tl * 37) > 0.7)
    if "weak" in fx:
        c = src_to_screen(M, 0.47, 0.63, src)
        pulse = 0.5 + 0.5 * math.sin(tl * 7)
        g = np.exp(-(((np.arange(W)[None, :] - c[0]) / 260) ** 2 + ((np.arange(H)[:, None] - c[1]) / 220) ** 2)).astype(np.float32)
        a += g[..., None] * np.array([0.9, 0.08, 0.05], np.float32) * (0.25 + 0.3 * pulse)
    return bloom(a, 0.80, 0.30, 20), look


def shot_gen(i, t, extra=1.0):
    s0, s1, kind, (name, opts), trans = SHOTS[i]
    a = GENS[name](t - s0, s1 - s0, opts)
    if extra != 1.0:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, extra)
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return a, None


def raw(i, t, extra=1.0):
    return (shot_image if SHOTS[i][2] == "img" else shot_gen)(i, t, extra)[0]


# ---------------- captions ----------------
FN = ImageFont.truetype(FONT, 84)
FE = ImageFont.truetype(FONT, 112)


def captions(a, t):
    ci = None
    for k in range(len(CAPS)):
        if CAPS[k][0] <= t < cap_end(k):
            ci = k
    if ci is None:
        return a
    t0, parts = CAPS[ci]
    ev = caption_chars(ci)
    shown = sum(1 for te, _ in ev if te <= t)
    words = [(w, em) for txt, em in parts for w in txt.split(" ")]
    space, maxw = 24, W * 0.88
    lines, cur, cw = [], [], 0
    for w, em in words:
        f = FE if em else FN
        ww = f.getlength(w)
        if cur and cw + space + ww > maxw:
            lines.append((cur, cw))
            cur, cw = [], 0
        cw += (space if cur else 0) + ww
        cur.append((w, em, ww))
    lines.append((cur, cw))
    lh = 124
    pop = 1 - ease_out(clamp((t - t0) / 0.12))
    y = H * 0.745 - (len(lines) - 1) * lh / 2 + 14 * pop
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shadow = Image.new("L", (W, H), 0)
    dl, ds = ImageDraw.Draw(layer), ImageDraw.Draw(shadow)
    k = 0
    cur_xy = None
    for line, lw in lines:
        x = (W - lw) / 2
        for w, em, ww in line:
            f = FE if em else FN
            vis = max(0, min(len(w), shown - k))
            k += len(w) + 1
            if vis:
                part = w[:vis]
                colr = (255, 204, 36, 255) if em else (255, 255, 255, 255)
                ds.text((x + 4, y + 9), part, font=f, fill=200, anchor="ls", stroke_width=8)
                dl.text((x, y), part, font=f, fill=colr, anchor="ls", stroke_width=7, stroke_fill=(10, 10, 14, 255))
                cur_xy = (x + f.getlength(part) + 8, y, f)
            x += ww + space
        y += lh
    if cur_xy and (shown < len(ev) or int(t * 4) % 2 == 0) and t - t0 < 0.9:
        cx, cy, f = cur_xy
        dl.rectangle((cx, cy - f.size * 0.76, cx + 9, cy + 6), fill=(255, 204, 36, 255))
    sh = np.asarray(shadow.filter(ImageFilter.GaussianBlur(7)), np.float32) / 255 * 0.75
    a *= (1 - sh)[..., None]
    L = np.asarray(layer, np.float32) / 255
    al = L[..., 3:4]
    a *= 1 - al
    a += L[..., :3] * al
    return a


# ---------------- frame assembly ----------------
def shot_at(t):
    for i, s in enumerate(SHOTS):
        if s[0] <= t < s[1]:
            return i
    return len(SHOTS) - 1


def hblur(a, k=12):
    return cv2.blur(a, (k * 2 + 1, 1))


def frame(fi):
    t = fi / FPS
    i = shot_at(t)
    s0, s1, kind, params, trans = SHOTS[i]
    lf = int(round((t - s0) * FPS))
    if lf < TR and i > 0 and trans not in ("fadein",):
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
            cur = raw(i, t, 1 + 0.45 * (1 - e))
            a = cur if lf >= 2 else raw(i - 1, t, 1.35) * 0.5 + cur * 0.5
            if lf < 4:
                big = cv2.warpAffine(a, cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.07), (W, H), borderMode=cv2.BORDER_REFLECT)
                a = a * 0.6 + big * 0.4
        elif trans == "flash":
            a = raw(i, t)
            a = a + (1 - a) * max(0.0, 1 - q * 1.2)
        elif trans == "glitch":
            a = raw(i, t) if lf > 1 else raw(i - 1, t)
            r = np.random.default_rng(fi)
            sh = int((1 - q) * 34) + 2
            a = a.copy()
            a[..., 0] = np.roll(a[..., 0], sh, 1)
            a[..., 2] = np.roll(a[..., 2], -sh, 1)
            for _ in range(7):
                y0 = int(r.integers(0, H - 60))
                hh = int(r.integers(8, 110))
                a[y0:y0 + hh] = np.roll(a[y0:y0 + hh], int(r.integers(-90, 90)), 1)
            if lf == 0:
                a *= 0.35
        elif trans == "paper":
            e = ease_out(q)
            prev, cur = raw(i - 1, t), raw(i, t)
            off = int(H * (1 - e))
            ang = -5 * (1 - e)
            M = cv2.getRotationMatrix2D((W / 2, H), ang, 1.0)
            M[1, 2] += off
            cw = cv2.warpAffine(cur, M, (W, H), borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
            mask = (cw[..., 0] >= 0).astype(np.float32)
            shm = cv2.GaussianBlur(np.roll(mask, -18, 0), (0, 0), 14)
            a = prev * (1 - 0.6 * shm)[..., None] * (1 - mask[..., None]) + np.clip(cw, 0, None) * mask[..., None]
        elif trans == "burn":
            cur, prev = raw(i, t), raw(i - 1, t)
            e = ease(q)
            a = prev * (1 - e) + cur * e
            a = a + np.array([1.0, 0.55, 0.15], np.float32) * math.sin(math.pi * q) * 0.7
        elif trans == "cut":
            a = raw(i, t, 1 + 0.10 * (1 - ease_out(q)))
        else:
            a = raw(i, t)
    else:
        a = raw(i, t)
    # impact shake + chroma
    for ti in IMPACTS:
        if ti <= t < ti + 0.4 and ti > 0:
            k = 1 - (t - ti) / 0.4
            M = np.float32([[1, 0, 16 * k * math.sin(t * 91)], [0, 1, 16 * k * math.cos(t * 73)]])
            a = cv2.warpAffine(a, M, (W, H), borderMode=cv2.BORDER_REFLECT)
            sh = int(8 * k)
            if sh:
                a = a.copy()
                a[..., 0] = np.roll(a[..., 0], sh, 1)
                a[..., 2] = np.roll(a[..., 2], -sh, 1)
    if t < 0.4:
        a = a * ease(t / 0.4)
    if t > DUR - 0.6:
        a = a * (1 - ease((t - (DUR - 0.6)) / 0.6))
    a = captions(a, t)
    look = params[2] if kind == "img" else "now"
    return finish(a, fi, 6.0 if look == "past" else 2.4)


def worker(job):
    a, b, path = job
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)
    for fi in range(a, b):
        p.stdin.write(frame(fi).tobytes())
    p.stdin.close()
    p.wait()
    return path


if __name__ == "__main__":
    out = os.path.join(ROOT, "renders")
    if sys.argv[1] == "stills":
        for tt in sys.argv[2].split(","):
            Image.fromarray(frame(int(round(float(tt) * FPS)))).save(f"{ROOT}/previews/s_{tt}.png")
        sys.exit()
    nw = 4
    # interleave chunks so heavy scenes are spread across workers
    chunk = 60
    jobs = [(a, min(a + chunk, NFR), f"{out}/c{a:05d}.mp4") for a in range(0, NFR, chunk)]
    with Pool(nw) as pool:
        parts = pool.map(worker, jobs, chunksize=1)
    with open(f"{out}/parts.txt", "w") as fh:
        for pth in parts:
            fh.write(f"file '{pth}'\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{out}/parts.txt", "-c", "copy", f"{out}/picture.mp4"], check=True)
    print("done")
