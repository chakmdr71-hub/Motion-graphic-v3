"""Original animated scenes (no source footage): 3D paper-cut map, sewer
network map, title VFX background, journey recap infographic."""
import math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFilter
from textfx import font, F_ANTON, F_INTER, F_INTER_B, alpha_blit, ease_out, ease_io, back_out, AQUA, RED, AMBER, GREEN, WHITE

W, H = 1080, 1920
M = 2000  # map texture size

def _persp(tex, tilt, zoom, rot, cx, cy, out=(W, H)):
    """Project a square map texture with a tilted 3D-ish camera."""
    h, w = tex.shape[:2]
    # camera: rotate+zoom around (cx,cy) in texture, then tilt (top narrower)
    c, s = math.cos(rot), math.sin(rot)
    half_w, half_h = 700 / zoom, 1150 / zoom
    pts = []
    for dx, dy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x, y = dx * half_w, dy * half_h
        pts.append([cx + x * c - y * s, cy + x * s + y * c])
    src = np.float32(pts)
    k = tilt  # 0..0.45 top shrink
    dst = np.float32([[W * k, -H * 0.05], [W * (1 - k), -H * 0.05], [W * 1.12, H * 1.02], [-W * 0.12, H * 1.02]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(tex, Hm, out, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img, Hm

def _proj(Hm, x, y):
    v = Hm @ np.array([x, y, 1.0]); return v[0] / v[2], v[1] / v[2]

def _fog(img, strength=1.0, color=(220, 225, 230)):
    g = np.linspace(1, 0, int(H * 0.38)) ** 1.6 * strength
    img[:len(g)] = img[:len(g)] * (1 - g[:, None, None]) + np.array(color, np.float32) * g[:, None, None]
    return img

# ------------------------------------------------------------ map_sea
_sea = None
RIVER = None
def _build_sea_map():
    global _sea, RIVER
    rnd = random.Random(7)
    img = Image.new("RGB", (M, M), (32, 92, 140))
    d = ImageDraw.Draw(img)
    # ocean gradient
    arr = np.array(img, np.float32)
    yy, xx = np.mgrid[0:M, 0:M]
    arr *= (0.85 + 0.25 * (1 - (xx + yy) / (2 * M)))[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    # coastline polygon (land top-left, sea bottom-right)
    coast = []
    for i in range(41):
        t = i / 40
        x = -100 + t * (M + 200)
        y = M * 1.25 - t * M * 0.95 + math.sin(t * 17) * 50 + math.sin(t * 41) * 22
        coast.append((x, y))
    land = [(-100, -100), (M + 100, -100)] + coast[::-1]
    # paper-cut layered land: darker offset layers beneath
    for k, col in [(4, (120, 100, 70)), (3, (160, 138, 98)), (2, (196, 176, 132)), (1, (222, 204, 160)), (0, (238, 226, 192))]:
        off = k * 9
        poly = [(x + off * 0.6, y + off) for x, y in land]
        d.polygon(poly, fill=col)
    # shore foam line
    d.line(coast, fill=(250, 250, 245), width=6)
    # green patches (farms)
    for _ in range(90):
        x, y = rnd.uniform(0, M), rnd.uniform(0, M)
        if y < M * 1.2 - x * 0.95 - 120:
            r = rnd.uniform(25, 70)
            d.rounded_rectangle([x, y, x + r * 1.6, y + r], 10, fill=rnd.choice([(170, 196, 120), (150, 184, 110), (190, 205, 140)]))
    # river: from city (top-left) meandering to the coast
    pts = []
    for i in range(60):
        t = i / 59
        x = 330 + t * 900 + math.sin(t * 9) * 120
        y = 380 + t * 900 + math.cos(t * 7) * 90
        pts.append((x, y))
    RIVER = pts
    d.line(pts, fill=(70, 140, 190), width=34, joint="curve")
    d.line(pts, fill=(110, 180, 220), width=16, joint="curve")
    # city blocks
    for _ in range(170):
        a = rnd.uniform(0, 6.28); r = abs(rnd.gauss(0, 150))
        x, y = 330 + math.cos(a) * r, 330 + math.sin(a) * r * 0.8
        s = rnd.uniform(14, 34)
        d.rectangle([x + 5, y + 5, x + s + 5, y + s + 5], fill=(120, 110, 95))
        d.rectangle([x, y, x + s, y + s], fill=rnd.choice([(250, 250, 248), (225, 228, 232), (205, 210, 218)]))
    # subtle grid
    for g in range(0, M, 125):
        d.line([(g, 0), (g, M)], fill=(255, 255, 255), width=1)
        d.line([(0, g), (M, g)], fill=(255, 255, 255), width=1)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    _sea = np.array(img)

def _pin(frame, x, y, label, col, u):
    if u <= 0: return
    s = back_out(u / 0.3)
    spr = Image.new("RGBA", (420, 300), (0, 0, 0, 0)); d = ImageDraw.Draw(spr)
    f = font(F_ANTON, 64); tw = f.getlength(label)
    bx0, bx1 = 210 - tw / 2 - 26, 210 + tw / 2 + 26
    d.rounded_rectangle([bx0 + 6, 46, bx1 + 6, 146], 20, fill=(0, 0, 0, 110))
    d.rounded_rectangle([bx0, 40, bx1, 140], 20, fill=col + (255,))
    d.polygon([(190, 138), (230, 138), (210, 176)], fill=col + (255,))
    d.text((210, 92), label, font=f, fill=(255, 255, 255, 255), anchor="mm")
    d.ellipse([196, 186, 224, 214], fill=(255, 255, 255, 255), outline=col + (255,), width=6)
    if s != 1: spr = spr.resize((max(2, int(420 * s)), max(2, int(300 * s))), Image.BICUBIC)
    alpha_blit(frame, spr, x, y - 200 * s / 2 + 50 * s, "c", min(1, u / 0.1))

def map_sea(t, dur):
    if _sea is None: _build_sea_map()
    p = t / dur
    tilt = 0.22 + 0.06 * ease_io(p)
    img, Hm = _persp(_sea, tilt, 0.9 + 0.25 * ease_io(p), -0.42 + 0.16 * p, 640 + 160 * p, 600 + 200 * p)
    img = img.astype(np.float32)
    # animated dashed route along the river (city -> sea)
    q = ease_out(p / 0.75)
    n = max(2, int(len(RIVER) * q))
    pts = np.array([_proj(Hm, x, y) for x, y in RIVER[:n]], np.int32)
    lay = np.zeros((H, W, 3), np.float32)
    for i in range(len(pts) - 1):
        if (i // 2) % 2 == 0:
            cv2.line(lay, tuple(map(int, pts[i])), tuple(map(int, pts[i + 1])), (255, 70, 70), 12, cv2.LINE_AA)
    glow = cv2.GaussianBlur(lay, (0, 0), 10)
    img = img + glow * 0.8
    m = lay.max(2) > 0
    img[m] = lay[m]
    img = _fog(img, 0.9, (226, 232, 238))
    cx, cy = _proj(Hm, 330, 330)
    _pin(img, cx, cy, "SHAHAR", (40, 44, 56), t / 0.25)
    rx, ry = _proj(Hm, *RIVER[30])
    _pin(img, rx, ry, "NADI?", (30, 120, 220), (t - 0.08) / 1)
    sx, sy = _proj(Hm, *RIVER[-1])
    _pin(img, sx + 60, sy + 60, "SAMUDRA?", (230, 50, 60), (t - 0.45))
    return img

# ------------------------------------------------------------ map_network
_net = None
def _build_net():
    global _net
    rnd = random.Random(3)
    base = np.zeros((M, M, 3), np.uint8); base[:] = (34, 20, 10)  # BGR-ish dark navy (we use RGB: so swap)
    base[:] = (10, 20, 36)
    sp = 170
    n = M // sp + 1
    # streets
    for i in range(n):
        cv2.line(base, (i * sp, 0), (i * sp, M), (24, 40, 64), 18)
        cv2.line(base, (0, i * sp), (M, i * sp), (24, 40, 64), 18)
    # building blocks with extruded shading
    for i in range(n):
        for j in range(n):
            x0, y0 = i * sp + 16, j * sp + 16
            for _ in range(rnd.randint(2, 5)):
                w, h = rnd.randint(30, 70), rnd.randint(30, 70)
                x, y = x0 + rnd.randint(0, sp - 40 - w), y0 + rnd.randint(0, sp - 40 - h)
                cv2.rectangle(base, (x + 6, y + 8), (x + w + 6, y + h + 8), (4, 8, 16), -1)
                c = rnd.choice([(30, 52, 82), (36, 60, 92), (26, 44, 70)])
                cv2.rectangle(base, (x, y), (x + w, y + h), c, -1)
                cv2.rectangle(base, (x, y), (x + w, y + h), (52, 84, 120), 1)
    # spanning tree over street grid, rooted at the plant (bottom-right)
    root = (n - 2, n - 2)
    nodes = [(i, j) for i in range(1, n - 1) for j in range(1, n - 1)]
    parent = {root: None}; depth = {root: 0}; order = [root]
    frontier = [root]
    while frontier:
        nxt = []
        rnd.shuffle(frontier)
        for (i, j) in frontier:
            nb = [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
            rnd.shuffle(nb)
            for q in nb:
                if q in depth or q not in nodes: continue
                if rnd.random() < 0.82 or not nxt:
                    parent[q] = (i, j); depth[q] = depth[(i, j)] + 1; nxt.append(q); order.append(q)
        frontier = nxt
    sub = {k: 1 for k in parent}
    for k in sorted(parent, key=lambda k: -depth[k]):
        if parent[k]: sub[parent[k]] += sub[k]
    edges = []
    for k, pa in parent.items():
        if pa is None: continue
        edges.append((k, pa, depth[k], sub[k]))
    _net = dict(base=base, edges=edges, sp=sp, root=root, maxd=max(depth.values()))

def map_network(t, dur):
    if _net is None: _build_net()
    p = t / dur
    sp = _net["sp"]; rx, ry = _net["root"]
    tex = _net["base"].copy()
    lay = np.zeros_like(tex)
    grow = ease_out(p / 0.62) * (_net["maxd"] + 1)
    for (a, b, dpt, sz) in _net["edges"]:
        f = grow - (dpt - 1)
        if f <= 0: continue
        f = min(1, f)
        bx, by = b[0] * sp, b[1] * sp; ax, ay = a[0] * sp, a[1] * sp
        ex, ey = bx + (ax - bx) * f, by + (ay - by) * f
        wdt = int(3 + 3.2 * math.log1p(sz))
        cv2.line(lay, (bx, by), (int(ex), int(ey)), (40, 200, 255), wdt, cv2.LINE_AA)
        if f >= 1 and sz == 1:
            cv2.circle(lay, (ax, ay), 9, (255, 200, 60), -1, cv2.LINE_AA)  # houses (leaves)
    # flowing particles toward the plant
    if p > 0.25:
        for k, (a, b, dpt, sz) in enumerate(_net["edges"]):
            if dpt - 1 > grow - 1: continue
            ph = (t * 1.6 + k * 0.37) % 1
            x = a[0] * sp + (b[0] - a[0]) * sp * ph; y = a[1] * sp + (b[1] - a[1]) * sp * ph
            cv2.circle(lay, (int(x), int(y)), 5, (200, 255, 255), -1, cv2.LINE_AA)
    # plant
    px, py = rx * sp, ry * sp
    for r, c in [(70, (40, 200, 255)), (44, (20, 90, 140))]:
        cv2.circle(lay, (px, py), r, c, -1, cv2.LINE_AA)
    cv2.circle(lay, (px, py), 70, (220, 250, 255), 5, cv2.LINE_AA)
    small = cv2.resize(lay, (M // 4, M // 4), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (M, M))
    tex = np.clip(tex.astype(np.float32) + glow.astype(np.float32) * 1.3 + lay.astype(np.float32), 0, 255).astype(np.uint8)
    cx = 900 + 520 * ease_io(p); cy = 950 + 520 * ease_io(p)
    img, Hm = _persp(tex, 0.18 + 0.12 * ease_io(p), 0.95 + 0.55 * ease_io(p), 0.25 - 0.3 * p, cx, cy)
    img = _fog(img.astype(np.float32), 0.85, (8, 16, 30))
    if p > 0.55:
        X, Y = _proj(Hm, px, py)
        _pin(img, X, Y - 40, "STP", (20, 150, 200), (t - dur * 0.55))
    return img

# ------------------------------------------------------------ title bg
_parts = None
def title_bg(t, dur):
    global _parts
    if _parts is None:
        r = np.random.default_rng(5); _parts = r.random((140, 4))
    w, h = 270, 480
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / 60
    v = (np.sin(xx * 2.1 + t * 1.3 + np.sin(yy * 1.7 + t)) + np.sin(yy * 2.6 - t * 1.1 + np.sin(xx * 1.3 - t * 0.7)))
    c = np.clip(1 - np.abs(v) * 0.9, 0, 1) ** 4
    c = cv2.resize(c, (W, H), interpolation=cv2.INTER_CUBIC)
    vgrad = np.linspace(1.0, 0.25, H)[:, None]
    img = np.zeros((H, W, 3), np.float32)
    img += np.array([4, 16, 26], np.float32)
    img += (c * vgrad)[..., None] * np.array([40, 140, 170], np.float32)
    # god rays
    ang = np.arctan2(np.arange(H)[:, None] + 300, np.arange(W)[None, :] - 540)
    rays = (np.sin(ang * 22 + t * 0.6) * 0.5 + 0.5) ** 6 * np.linspace(0.6, 0, H)[:, None]
    img += rays[..., None] * np.array([60, 140, 160], np.float32)
    # particles (bubbles / dust)
    for px, py, ps, pv in _parts:
        x = int(px * W + math.sin(t + pv * 6) * 20); y = int((py * H - t * (40 + 120 * pv)) % H)
        cv2.circle(img, (x, y), int(1 + ps * 3), (120, 220, 240), -1, cv2.LINE_AA)
    return img

# ------------------------------------------------------------ recap
STAGES = [("FLUSH", (255, 186, 20)), ("SEWER", (150, 160, 175)), ("SCREENING", (255, 140, 60)),
          ("BACTERIA", (90, 255, 150)), ("UV CLEAN", (40, 226, 255)), ("PRAKRITI", (90, 230, 120))]
_paper = None
def recap(t, dur):
    global _paper
    if _paper is None:
        r = np.random.default_rng(1)
        n = cv2.GaussianBlur(r.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (0, 0), 1.2)
        n = cv2.resize(n, (W, H))
        base = np.zeros((H, W, 3), np.float32) + np.array([236, 226, 205], np.float32)
        _paper = base + n[..., None] * 6
    img = _paper.copy()
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(pil)
    ys = [380 + i * 245 for i in range(6)]
    xs = [330 if i % 2 == 0 else 750 for i in range(6)]
    p = t / dur
    step = 0.34
    # path (paper strip with shadow), drawn progressively
    pts = []
    for i in range(5):
        for k in range(21):
            u = k / 20
            x = xs[i] + (xs[i + 1] - xs[i]) * ease_io(u); y = ys[i] + (ys[i + 1] - ys[i]) * u
            pts.append((x, y))
    prog = min(1, max(0, (t - 0.1) / (step * 5 + 0.05)))
    m = max(2, int(len(pts) * prog))
    d.line([(x + 6, y + 8) for x, y in pts[:m]], fill=(150, 130, 100, 255), width=26, joint="curve")
    d.line(pts[:m], fill=(250, 246, 236, 255), width=26, joint="curve")
    d.line(pts[:m], fill=(40, 170, 220, 255), width=8, joint="curve")
    for i, (lab, col) in enumerate(STAGES):
        u = t - 0.1 - i * step
        if u <= 0: continue
        s = back_out(u / 0.3)
        r = 62 * s
        x, y = xs[i], ys[i]
        d.ellipse([x - r + 7, y - r + 10, x + r + 7, y + r + 10], fill=(140, 118, 88, 255))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(252, 249, 240, 255))
        d.ellipse([x - r * 0.78, y - r * 0.78, x + r * 0.78, y + r * 0.78], fill=col + (255,))
        d.text((x, y + 2), f"{i + 1:02d}", font=font(F_ANTON, max(8, int(58 * s))), fill=(255, 255, 255, 255), anchor="mm")
        a = min(1, u / 0.2)
        lx = x + 100 if i % 2 == 0 else x - 100
        anchor = "lm" if i % 2 == 0 else "rm"
        d.text((lx + 4, y + 5), lab, font=font(F_ANTON, 70), fill=(150, 130, 100, int(255 * a)), anchor=anchor)
        d.text((lx, y), lab, font=font(F_ANTON, 70), fill=(30, 34, 44, int(255 * a)), anchor=anchor)
    # header
    d.text((540, 215), "POORA SAFAR", font=font(F_ANTON, 96), fill=(30, 34, 44, 255), anchor="mm")
    d.rectangle([380, 280, 700, 288], fill=(40, 170, 220, 255))
    img = np.array(pil.convert("RGB"), np.float32)
    # gentle push-in
    z = 1.0 + 0.06 * p
    Mx = cv2.getRotationMatrix2D((540, 960), 0, z)
    return cv2.warpAffine(img, Mx, (W, H), borderMode=cv2.BORDER_REFLECT)

GFX = {"map_sea": map_sea, "map_network": map_network, "title": title_bg, "recap": recap}
