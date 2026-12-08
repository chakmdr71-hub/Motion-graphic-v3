"""Original animated scenes. Each generator: f(tl, d, opts) -> float32 HxWx3 (0..1)."""
import math

import cv2
import numpy as np
import shapefile

from edl import H, W
from fxlib import (FONT, ROOT, TEX, back_out, clamp, ease, ease_in, ease_out, ellipse_pts, glow_add, lerp, paper_bg,
                   paper_layer, poly_mask, put_text, rays_bg, text_mask, xform, bloom, draw_brackets)

_cache = {}


def load_img(n):
    k = ("img", n)
    if k not in _cache:
        im = cv2.cvtColor(cv2.imread(f"{ROOT}/assets/img{n}.png"), cv2.COLOR_BGR2RGB)
        _cache[k] = im.astype(np.float32) / 255.0
    return _cache[k]


def cover(n, zoom=1.0, cx=0.5, cy=0.5):
    src = load_img(n)
    sh, sw = src.shape[:2]
    cw, ch = sw / zoom, sw * 16 / 9 / zoom
    if ch > sh / zoom:
        ch = sh / zoom
        cw = ch * 9 / 16
    x = clamp(cx * sw - cw / 2, 0, sw - cw)
    y = clamp(cy * sh - ch / 2, 0, sh - ch)
    s = W / cw
    M = np.float32([[s, 0, -x * s], [0, s, -y * s]])
    return cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def camera(a, zoom=1.0, rot=0.0, dx=0.0, dy=0.0, cx=W / 2, cy=H / 2):
    if zoom == 1.0 and rot == 0.0 and dx == 0 and dy == 0:
        return a
    M = cv2.getRotationMatrix2D((cx, cy), math.degrees(rot), zoom)
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# =============== 1. brain disintegrating into particles ===============
def disintegrate(tl, d, o):
    if "dis" not in _cache:
        base = cover(1, 1.05, 0.5, 0.47)
        r = np.random.default_rng(9)
        nz = cv2.resize(r.random((14, 8)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        nz = nz + 0.18 * cv2.resize(r.random((70, 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        nz = (nz - nz.min()) / (nz.max() - nz.min())
        # only the brain (not the dark backdrop) should dissolve: protect dark pixels
        lum = base.mean(2)
        bm = (lum > 0.22).astype(np.float32)
        bm = cv2.GaussianBlur(bm, (0, 0), 6)
        n = 14000
        ys = r.integers(0, H, n * 3)
        xs = r.integers(0, W, n * 3)
        keep = bm[ys, xs] > 0.5
        ys, xs = ys[keep][:n], xs[keep][:n]
        _cache["dis"] = dict(base=base, nz=nz, bm=bm, xs=xs.astype(np.float32), ys=ys.astype(np.float32),
                             pn=nz[ys, xs], pc=base[ys, xs], vx=r.normal(60, 90, len(xs)).astype(np.float32),
                             vy=r.normal(-230, 90, len(xs)).astype(np.float32), ph=r.random(len(xs)).astype(np.float32) * 6.28)
    c = _cache["dis"]
    thr = 0.92 * ease_in(clamp((tl - 0.25) / (d - 0.45))) ** 0.7 if tl > 0.25 else -1
    bg = np.zeros((H, W, 3), np.float32) + np.array([0.015, 0.025, 0.045], np.float32)
    nz, bm = c["nz"], c["bm"]
    alive = np.clip((nz - thr) / 0.02, 0, 1) * bm + (1 - bm)
    a = bg * (1 - alive[..., None]) + c["base"] * alive[..., None]
    edge = np.clip(1 - np.abs(nz - thr) / 0.03, 0, 1) * bm * (thr > 0)
    glowc = np.array([1.0, 0.55, 0.18], np.float32)
    a += edge[..., None] * glowc * 1.4
    # particles
    if thr > 0:
        sel = c["pn"] < thr
        age = (thr - c["pn"][sel]) * d * 1.3
        x = c["xs"][sel] + c["vx"][sel] * age + 25 * np.sin(age * 4 + c["ph"][sel])
        y = c["ys"][sel] + c["vy"][sel] * age - 60 * age * age
        al = np.exp(-age * 1.6)
        ok = (x >= 0) & (x < W - 2) & (y >= 0) & (y < H - 2)
        x, y, al = x[ok].astype(np.int32), y[ok].astype(np.int32), al[ok]
        col = c["pc"][sel][ok] * 0.6 + glowc * 0.6
        acc = np.zeros((H, W, 3), np.float32)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            np.add.at(acc, (y + dy, x + dx), col * al[:, None] * 0.8)
        a += acc
        glow_add(a, acc + edge[..., None] * glowc, sigma=14, gain=1.2)
    a = camera(a, 1.0 + 0.06 * tl / d)
    return a


# =============== 2. paper-cut map: Europe -> France ===============
def _shapes():
    if "shp" not in _cache:
        sf = shapefile.Reader(f"{ROOT}/assets/map/naturalearth_lowres.shp")
        fields = [f[0] for f in sf.fields[1:]]
        out = []
        for sr in sf.shapeRecords():
            rec = dict(zip(fields, sr.record))
            pts = np.asarray(sr.shape.points, np.float32)
            parts = list(sr.shape.parts) + [len(pts)]
            for i in range(len(parts) - 1):
                p = pts[parts[i]:parts[i + 1]]
                if len(p) < 3:
                    continue
                if p[:, 0].max() < -30 or p[:, 0].min() > 60 or p[:, 1].max() < 25 or p[:, 1].min() > 75:
                    continue
                out.append((rec.get("name", ""), p))
        _cache["shp"] = out
    return _cache["shp"]


def map_scene(tl, d, o):
    p = ease(clamp(tl / (d * 0.85)))
    lon0, lat0, k = lerp(9.0, 3.2, p), lerp(50.5, 46.0, p), lerp(30.0, 92.0, p ** 1.3)
    cl = math.cos(math.radians(lat0))
    cy0 = H * 0.42

    def proj(ll):
        return np.stack([W / 2 + (ll[:, 0] - lon0) * k * cl, cy0 - (ll[:, 1] - lat0) * k], 1)

    a = paper_bg((0.11, 0.30, 0.37), 0)
    # graticule
    gr = np.zeros((H, W), np.uint8)
    for lon in range(-30, 61, 5):
        q = proj(np.array([[lon, 20], [lon, 80]], np.float32))
        cv2.line(gr, tuple(q[0].astype(int)), tuple(q[1].astype(int)), 255, 1, cv2.LINE_AA)
    for lat in range(25, 80, 5):
        q = proj(np.array([[-40, lat], [70, lat]], np.float32))
        cv2.line(gr, tuple(q[0].astype(int)), tuple(q[1].astype(int)), 255, 1, cv2.LINE_AA)
    a += (gr.astype(np.float32) / 255 * 0.06)[..., None]
    others, fr = [], []
    for name, pts in _shapes():
        q = proj(pts)
        if name == "France":
            if pts[:, 0].min() > -10:
                fr.append(q)
        else:
            others.append(q)
    paper_layer(a, poly_mask(others), (0.93, 0.88, 0.76), depth=1.0, tex=1)
    # France lifts off the page
    lift = ease_out(clamp((tl - 0.15) / 0.6))
    allp = np.concatenate(fr)
    cx, cy = allp[:, 0].mean(), allp[:, 1].mean()
    fr2 = [xform(q, cx, cy, 1 + 0.04 * lift, 0, -4 * lift, -10 * lift) for q in fr]
    paper_layer(a, poly_mask(fr2), (0.86, 0.24, 0.17), depth=1 + 3 * lift, tex=2, shadow=0.5)
    # label
    if tl > 0.55:
        s = back_out(clamp((tl - 0.55) / 0.3))
        tm = text_mask("FRANCE", 64, cx, cy - 40 * s - 10, sc=max(0.01, s))
        paper_layer(a, tm, (0.98, 0.95, 0.88), depth=1.2, tex=0)
    # pin drop on Marseille
    pm = proj(np.array([[5.37, 43.30]], np.float32))[0]
    pm = (pm - [cx, cy]) * (1 + 0.04 * lift) + [cx - 4 * lift, cy - 10 * lift]
    if tl > 0.85:
        u = clamp((tl - 0.85) / 0.35)
        yoff = (1 - back_out(u)) * -500
        x, y = pm[0], pm[1] + yoff
        r = 34
        pin = [ellipse_pts(x, y - 95, r, r, 40), np.array([[x - 22, y - 80], [x + 22, y - 80], [x, y]], np.float32)]
        if u >= 1:
            rr = (tl - 1.2) * 260
            ring = np.zeros((H, W), np.uint8)
            cv2.ellipse(ring, (int(x), int(y)), (int(rr), int(rr * 0.45)), 0, 0, 360, 255, 6, cv2.LINE_AA)
            a += (ring.astype(np.float32) / 255 * max(0, 1 - rr / 260) * 0.8)[..., None]
        paper_layer(a, poly_mask(pin), (0.98, 0.97, 0.94), depth=2.5, tex=0, shadow=0.55)
        paper_layer(a, poly_mask([ellipse_pts(x, y - 95, 14, 14, 30)]), (0.86, 0.2, 0.15), depth=0.3, tex=2)
    return camera(a, 1.0, math.radians(-2 + 2 * p))


# =============== 3. age card ===============
def agecard(tl, d, o):
    a = rays_bg((0.95, 0.72, 0.26), tl, n=12, strength=0.06)
    s = back_out(clamp(tl / 0.35))
    cx = lerp(W + 500, W / 2, s)
    cy = H * 0.40
    card = [xform(np.array([[-380, -300], [380, -300], [380, 300], [-380, 300]], np.float32), 0, 0, 1, math.radians(-3), cx, cy)]
    paper_layer(a, poly_mask(card), (0.97, 0.95, 0.89), depth=3, tex=0)
    # silhouette head (profile) — simple cut shapes
    hx, hy = cx - 200, cy - 20
    head = ellipse_pts(hx, hy - 70, 95, 115, 60)
    nose = np.array([[hx + 85, hy - 80], [hx + 125, hy - 40], [hx + 82, hy - 30]], np.float32)
    body = np.array([[hx - 150, cy + 290], [hx - 110, hy + 90], [hx - 30, hy + 45], [hx + 40, hy + 45], [hx + 120, hy + 95], [hx + 150, cy + 290]], np.float32)
    paper_layer(a, poly_mask([head, nose, body]), (0.16, 0.22, 0.36), depth=1.2, tex=1)
    n = int(round(44 * ease_out(clamp((tl - 0.15) / 0.65))))
    tm = text_mask(str(n), 300, cx + 150, cy - 40)
    paper_layer(a, tm, (0.85, 0.18, 0.14), depth=1.8, tex=2)
    tm2 = text_mask("SAAL", 90, cx + 150, cy + 170)
    paper_layer(a, tm2, (0.16, 0.22, 0.36), depth=1.0, tex=1)
    return camera(a, 1.0 + 0.05 * tl / d)


# =============== 4. big paper question mark ===============
def question(tl, d, o):
    a = paper_bg((0.20, 0.05, 0.07), 0)
    for i, (r, c) in enumerate(((900, (0.27, 0.07, 0.09)), (680, (0.33, 0.08, 0.10)), (470, (0.40, 0.09, 0.11)))):
        rr = r * (1 + 0.02 * math.sin(tl * 2 + i))
        paper_layer(a, poly_mask([ellipse_pts(W / 2, H * 0.42, rr, rr, 120, wob=0.01, seed=i)]), c, depth=1.5, tex=i % 3)
    u = clamp((tl - 0.05) / 0.32)
    s = lerp(2.6, 1.0, back_out(u))
    rot = math.radians(lerp(-25, -6, ease_out(u)) + 2 * math.sin(tl * 1.5))
    tm = text_mask("?", 980, W / 2, H * 0.44, rot=rot, sc=s)
    paper_layer(a, tm, (0.97, 0.92, 0.82), depth=4.5, tex=1, shadow=0.6)
    # floating paper bits
    r = np.random.default_rng(2)
    bits = []
    for i in range(16):
        x = r.random() * W
        y = (r.random() * H - tl * (40 + 60 * r.random())) % H
        sz = 10 + 18 * r.random()
        bits.append(xform(np.array([[-sz, -sz * 0.6], [sz, -sz * 0.6], [sz, sz * 0.6], [-sz, sz * 0.6]], np.float32), 0, 0, 1, tl * (r.random() - 0.5) * 3 + i, x, y))
    paper_layer(a, poly_mask(bits), (0.95, 0.85, 0.7), depth=1.0, tex=2)
    # moving spotlight
    lx = W * (0.3 + 0.4 * math.sin(tl * 1.1))
    spot = np.exp(-(((np.arange(W)[None, :] - lx) / 500) ** 2 + ((np.arange(H)[:, None] - H * 0.4) / 800) ** 2)).astype(np.float32)
    a *= (0.65 + 0.55 * spot)[..., None]
    sh = 18 * math.exp(-max(0, tl - 0.37) * 9) if tl > 0.37 else 0
    return camera(a, 1.0 + 0.03 * tl, 0, sh * math.sin(tl * 90), sh * math.cos(tl * 70))


# =============== 5. married couple ===============
def _person(x, y, sc, woman=False):
    head = ellipse_pts(x, y - 330 * sc, 62 * sc, 66 * sc, 50)
    if woman:
        body = np.array([[x - 70, y - 250], [x + 70, y - 250], [x + 140, y], [x - 140, y]], np.float32)
        hair = ellipse_pts(x, y - 345 * sc, 72 * sc, 60 * sc, 40)
        return [hair, head, xform(body, x, y, sc)]
    body = np.array([[x - 95, y - 250], [x + 95, y - 250], [x + 85, y], [x - 85, y]], np.float32)
    return [head, xform(body, x, y, sc)]


def _heart(x, y, s):
    t = np.linspace(0, 2 * np.pi, 60)
    hx = 16 * np.sin(t) ** 3
    hy = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([x + hx * s, y + hy * s], 1)


def couple(tl, d, o):
    a = rays_bg((0.98, 0.79, 0.66), tl, n=16, strength=0.05)
    ground = np.array([[0, H * 0.62], [W, H * 0.60], [W, H], [0, H]], np.float32)
    paper_layer(a, poly_mask([ground]), (0.90, 0.55, 0.45), depth=1.5, tex=2)
    by = H * 0.62
    for i, (x, col, wmn) in enumerate(((W * 0.36, (0.15, 0.24, 0.40), False), (W * 0.64, (0.10, 0.50, 0.52), True))):
        u = back_out(clamp((tl - 0.05 - 0.12 * i) / 0.4))
        y = by + (1 - u) * 900
        for k, pc in enumerate(_person(x, y, 1.0, wmn)):
            c = (0.25, 0.14, 0.10) if (wmn and k == 0) else col
            paper_layer(a, poly_mask([pc]), c, depth=2.2, tex=k % 3)
    u = back_out(clamp((tl - 0.45) / 0.35))
    if u > 0:
        rc = np.zeros((H, W), np.uint8)
        for dx in (-50, 50):
            cv2.circle(rc, (int(W / 2 + dx * u), int(H * 0.22)), int(80 * u) + 1, 255, int(22 * u) + 1, cv2.LINE_AA)
        paper_layer(a, rc, (0.98, 0.80, 0.30), depth=2.5, tex=0)
    r = np.random.default_rng(3)
    hearts = []
    for i in range(7):
        st = 0.3 + 0.12 * i
        if tl > st:
            q = tl - st
            hearts.append(_heart(W * (0.15 + 0.7 * r.random()), H * 0.55 - q * 380, 3.2 + 1.5 * r.random()))
    if hearts:
        paper_layer(a, poly_mask(hearts), (0.88, 0.20, 0.25), depth=1.5, tex=1)
    return camera(a, 1.0 + 0.04 * tl / d)


# =============== 6. paper-cut brain cross-section (hydrocephalus) ===============
PB_T0, PB_T1 = 36.04, 43.74


def _ventricles(cx, cy, rx, ry, s):
    sx, sy = rx * s, ry * s
    lobes = [ellipse_pts(cx + dx * sx, cy + dy * sy, ex * sx + 3, ey * sy + 3, 64, rot=rt, wob=0.015, wf=5, seed=j)
             for j, (dx, dy, ex, ey, rt) in enumerate(((-0.30, -0.34, 0.30, 0.42, 0.25), (0.30, -0.34, 0.30, 0.42, -0.25),
                                                        (-0.33, 0.36, 0.33, 0.44, -0.3), (0.33, 0.36, 0.33, 0.44, 0.3)))]
    bridge = np.array([[cx - 0.22 * sx, cy - 0.5 * sy], [cx + 0.22 * sx, cy - 0.5 * sy], [cx + 0.22 * sx, cy + 0.5 * sy], [cx - 0.22 * sx, cy + 0.5 * sy]], np.float32)
    return lobes + [bridge]


def paperbrain(tl, d, o):
    cam = o["cam"]
    T = {0: 36.04, 1: 38.50, 2: 40.56}[cam] + tl
    u = clamp((T - PB_T0) / (PB_T1 - PB_T0))
    s = 0.14 + 0.74 * ease(u) ** 0.9
    cx, cy, rx, ry = W / 2, H * 0.42, 360, 455
    a = paper_bg((0.07, 0.12, 0.21), 0)
    # skull
    paper_layer(a, poly_mask([ellipse_pts(cx, cy, rx + 48, ry + 48, 160, seed=1)]), (0.93, 0.89, 0.79), depth=3, tex=0)
    paper_layer(a, poly_mask([ellipse_pts(cx, cy, rx + 18, ry + 18, 160, seed=2)]), (0.30, 0.13, 0.15), depth=0.6, tex=1, shadow=0.2)
    # tissue with folds
    tis = ellipse_pts(cx, cy, rx, ry, 220, wob=0.022, wf=26, seed=3)
    paper_layer(a, poly_mask([tis]), (0.91, 0.63, 0.63), depth=1.8, tex=2)
    folds = np.zeros((H, W), np.uint8)
    rr_ = np.random.default_rng(8)
    for kk in range(30):
        th = kk / 30 * 2 * math.pi + rr_.uniform(-0.05, 0.05)
        r_in = max(0.50 + 0.15 * rr_.random(), s * 1.04)
        rs = np.linspace(0.97, r_in, 16)
        wig = 0.06 * np.sin(np.linspace(0, 3 * math.pi, 16) + kk)
        pts = np.stack([cx + rx * rs * np.cos(th + wig), cy + ry * rs * np.sin(th + wig)], 1).astype(np.int32)
        cv2.polylines(folds, [pts], False, 255, 6, cv2.LINE_AA)
        if kk % 2 == 0:
            br = pts[5:12] + np.int32([[int(18 * math.cos(th + 1.5)), int(18 * math.sin(th + 1.5))]])
            cv2.polylines(folds, [br], False, 255, 5, cv2.LINE_AA)
    cv2.line(folds, (int(cx), int(cy - ry * 0.98)), (int(cx), int(cy - ry * max(0.6, s * 0.75))), 255, 8, cv2.LINE_AA)
    cv2.line(folds, (int(cx), int(cy + ry * 0.98)), (int(cx), int(cy + ry * max(0.6, s * 0.75))), 255, 8, cv2.LINE_AA)
    paper_layer(a, folds, (0.68, 0.40, 0.43), depth=0.2, tex=1, edge=False, shadow=0.15)
    # ventricles / CSF
    ven = _ventricles(cx, cy, rx, ry, s)
    paper_layer(a, poly_mask(ven), (0.20, 0.50, 0.86), depth=1.2, tex=0, shadow=0.55)
    hl = _ventricles(cx - 8, cy - 10, rx, ry, s * 0.82)
    paper_layer(a, poly_mask(hl), (0.38, 0.68, 0.96), depth=0.0, tex=1, alpha=0.55)
    # wavy shimmer stripes inside fluid
    vm = poly_mask(ven).astype(np.float32) / 255
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    wav = (np.sin(yy / 22 + np.sin(xx / 60 + T * 2) * 1.5 + T * 3) > 0.92).astype(np.float32)
    a += (wav * vm * 0.12)[..., None]
    if cam == 0:  # drips feeding the fluid
        drops = []
        for j in range(8):
            st = j * 0.3
            q = tl - st
            if 0 < q < 0.5:
                y = lerp(H * 0.05, cy - 0.1 * ry, ease_in(q / 0.5))
                x = cx + (j % 3 - 1) * 70
                drops.append(np.concatenate([ellipse_pts(x, y, 16, 16, 30)[8:23], np.array([[x, y - 46]], np.float32)]))
            if 0.5 < q < 1.1:
                rr = (q - 0.5) * 300
                ring = np.zeros((H, W), np.uint8)
                cv2.ellipse(ring, (int(cx + (j % 3 - 1) * 70), int(cy - 0.1 * ry)), (int(rr), int(rr * 0.5)), 0, 0, 360, 255, 4, cv2.LINE_AA)
                a += (ring.astype(np.float32) / 255 * (1 - (q - 0.5) / 0.6) * 0.5)[..., None] * vm[..., None]
        if drops:
            paper_layer(a, poly_mask(drops), (0.40, 0.72, 0.98), depth=2.0, tex=0)
        if tl > 0.5:
            sc = back_out(clamp((tl - 0.5) / 0.3))
            tx, ty = cx + rx * 0.95, cy - ry * 0.98
            cv2.line(a, (int(cx + 0.3 * rx * s), int(cy - 0.3 * ry * s)), (int(tx - 120), int(ty + 30)), (0.98, 0.95, 0.88), 4, cv2.LINE_AA)
            tag = [xform(np.array([[-150, -48], [150, -48], [150, 48], [-150, 48]], np.float32), 0, 0, sc, math.radians(4), tx - 130, ty)]
            paper_layer(a, poly_mask(tag), (0.98, 0.95, 0.88), depth=2, tex=0)
            paper_layer(a, text_mask("CSF TARAL", 46, tx - 130, ty, rot=math.radians(-4), sc=sc), (0.12, 0.3, 0.6), depth=0, tex=1, edge=False)
    if cam == 2:  # pressure arrows pushing tissue outwards
        arr = []
        for kk in range(8):
            th = kk / 8 * 2 * math.pi + math.pi / 8
            pulse = 0.5 + 0.5 * math.sin(tl * 7 - kk)
            rr = s * 0.78 + 0.06 + 0.05 * pulse
            px, py = cx + rx * rr * math.cos(th), cy + ry * rr * math.sin(th)
            shape = np.array([[-26, -18], [26, -18], [26, -40], [70, 0], [26, 40], [26, 18], [-26, 18]], np.float32)
            arr.append(xform(shape, 0, 0, 0.9 + 0.2 * pulse, th, px, py))
        paper_layer(a, poly_mask(arr), (0.95, 0.25, 0.18), depth=2.5, tex=2)
        if tl > 1.9:
            sc = back_out(clamp((tl - 1.9) / 0.3))
            tx, ty = cx - rx * 0.45, cy - ry * 1.13
            tag = [xform(np.array([[-170, -50], [170, -50], [170, 50], [-170, 50]], np.float32), 0, 0, sc, math.radians(-3), tx, ty)]
            paper_layer(a, poly_mask(tag), (0.98, 0.95, 0.88), depth=2, tex=0)
            paper_layer(a, text_mask("PATLE UTAK", 50, tx, ty, rot=math.radians(3), sc=sc), (0.6, 0.15, 0.2), depth=0, tex=1, edge=False)
    if cam == 0:
        return camera(a, 1.0 + 0.06 * tl / d, math.radians(-2 + 2 * tl / d))
    if cam == 1:
        return camera(a, 1.28 + 0.08 * tl / d, 0, 0, 60, cx, cy)
    beat = 1.0 + 0.018 * max(0, math.sin(tl * 7))
    return camera(a, (1.08 - 0.06 * tl / d) * beat)


# =============== 7. hourglass ===============
def hourglass(tl, d, o):
    a = rays_bg((0.16, 0.45, 0.48), tl, n=18, strength=0.07)
    cx, cy = W / 2, H * 0.42
    rot = math.radians(3 * math.sin(tl * 1.3))
    hh, hw = 380, 230
    top_bulb = np.array([[-hw, -hh], [hw, -hh], [18, -14], [-18, -14]], np.float32)
    bot_bulb = np.array([[-18, 14], [18, 14], [hw, hh], [-hw, hh]], np.float32)
    glass = poly_mask([xform(top_bulb, 0, 0, 1, rot, cx, cy), xform(bot_bulb, 0, 0, 1, rot, cx, cy)])
    paper_layer(a, glass, (0.80, 0.93, 0.96), depth=1.5, tex=0, alpha=0.55)
    p = clamp(tl / d)
    lvl = lerp(0.20, 0.72, p)  # fraction of top bulb emptied (from top)
    ytop = -hh + (hh - 14) * lvl
    wtop = hw * (1 - (ytop + hh) / (hh - 14)) + 18
    sand_top = np.array([[-wtop, ytop], [wtop, ytop], [18, -16], [-18, -16]], np.float32)
    mh = lerp(80, 250, p)
    sand_bot = np.array([[-hw + 10, hh - 6], [hw - 10, hh - 6], [hw * 0.5, hh - mh * 0.75], [0, hh - mh], [-hw * 0.5, hh - mh * 0.75]], np.float32)
    stream = np.array([[-5, -14], [5, -14], [5, hh - mh], [-5, hh - mh]], np.float32)
    paper_layer(a, poly_mask([xform(q, 0, 0, 1, rot, cx, cy) for q in (sand_top, sand_bot, stream)]), (0.97, 0.70, 0.28), depth=1.0, tex=2)
    for yb in (-hh - 30, hh + 30):
        bar = np.array([[-hw - 70, yb - 30], [hw + 70, yb - 30], [hw + 70, yb + 30], [-hw - 70, yb + 30]], np.float32)
        paper_layer(a, poly_mask([xform(bar, 0, 0, 1, rot, cx, cy)]), (0.55, 0.32, 0.18), depth=2.5, tex=1)
    for sx in (-1, 1):
        post = np.array([[sx * (hw + 40) - 14, -hh - 10], [sx * (hw + 40) + 14, -hh - 10], [sx * (hw + 40) + 14, hh + 10], [sx * (hw + 40) - 14, hh + 10]], np.float32)
        paper_layer(a, poly_mask([xform(post, 0, 0, 1, rot, cx, cy)]), (0.62, 0.38, 0.22), depth=2.0, tex=0)
    return camera(a, 1.04 - 0.04 * p)


# =============== 8. neural network adapting ===============
def _net(seed):
    k = ("net", seed)
    if k not in _cache:
        r = np.random.default_rng(seed)
        pts = []
        while len(pts) < 230:
            x, y = r.uniform(-1, 1), r.uniform(-1, 1)
            if x * x + y * y < 1 and not ((x / 0.42) ** 2 + (y / 0.34) ** 2 < 1):
                pts.append((x, y))
        pts = np.array(pts, np.float32)
        P = np.stack([W / 2 + pts[:, 0] * 430, H * 0.42 + pts[:, 1] * 400], 1)
        edges = []
        for i in range(len(P)):
            dd = np.linalg.norm(P - P[i], axis=1)
            for j in np.argsort(dd)[1:4]:
                if i < j:
                    edges.append((i, j))
        # rerouting edges: link nodes across the void around its rim
        ang = np.arctan2(pts[:, 1] / 0.34, pts[:, 0] / 0.42)
        rimd = np.sqrt((pts[:, 0] / 0.42) ** 2 + (pts[:, 1] / 0.34) ** 2)
        rim = np.where(rimd < 1.5)[0]
        rim = rim[np.argsort(ang[rim])]
        new = [(rim[i], rim[(i + 1) % len(rim)]) for i in range(len(rim))]
        _cache[k] = (P, edges, new, r.random(len(edges) + len(new)).astype(np.float32))
    return _cache[k]


def neural(tl, d, o):
    gold = o["tone"] == "gold"
    col = np.array([1.0, 0.72, 0.28] if gold else [0.30, 0.82, 1.0], np.float32)
    P, edges, new, ph = _net(5 if gold else 7)
    a = np.zeros((H, W, 3), np.float32) + (np.array([0.03, 0.02, 0.01]) if gold else np.array([0.01, 0.02, 0.04])).astype(np.float32)
    lay = np.zeros((H, W, 3), np.float32)
    c = tuple(float(x) for x in col * 0.35)
    for (i, j) in edges:
        cv2.line(lay, tuple(P[i].astype(int)), tuple(P[j].astype(int)), c, 2, cv2.LINE_AA)
    grow = clamp((tl - 0.3) / (d * 0.75)) if not gold else 1.0
    nn = len(new)
    for k, (i, j) in enumerate(new):
        g = clamp(grow * nn * 1.2 - k * 1.0)
        if g <= 0:
            continue
        pe = P[i] + (P[j] - P[i]) * g
        cv2.line(lay, tuple(P[i].astype(int)), tuple(pe.astype(int)), tuple(float(x) for x in col * 0.9), 3, cv2.LINE_AA)
    # pulses
    allE = edges + [e for k, e in enumerate(new) if clamp(grow * nn * 1.2 - k) >= 1]
    sp = 1.6 if gold else 1.0
    for k, (i, j) in enumerate(allE):
        f = (tl * sp + ph[k % len(ph)]) % 1.0
        q = P[i] + (P[j] - P[i]) * f
        cv2.circle(lay, tuple(q.astype(int)), 4, tuple(float(x) for x in col * 1.3), -1, cv2.LINE_AA)
    for p_ in P:
        cv2.circle(lay, tuple(p_.astype(int)), 6, tuple(float(x) for x in col), -1, cv2.LINE_AA)
    # void (fluid) haze in the middle
    if not gold:
        vm = poly_mask([ellipse_pts(W / 2, H * 0.42, 170, 130, 80)]).astype(np.float32) / 255
        vm = cv2.GaussianBlur(vm, (0, 0), 25)
        a += vm[..., None] * np.array([0.05, 0.12, 0.25], np.float32)
    a += lay
    glow_add(a, lay, sigma=16, gain=1.6)
    if gold:
        flare = np.exp(-(RAD_C / 0.25) ** 2)[..., None] * col * 0.6 * (0.7 + 0.3 * math.sin(tl * 4))
        a += flare
    return camera(a, 1.05 + 0.08 * tl / d, math.radians(4 * tl / d))


_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
RAD_C = np.sqrt(((_xx - W / 2) / W) ** 2 + ((_yy - H * 0.42) / W) ** 2)


# =============== 9. IQ bell curve ===============
def iq(tl, d, o):
    a = paper_bg((0.08, 0.12, 0.20), 0)
    x0, x1, yb, hgt = 90, W - 90, H * 0.57, 540

    def X(v):
        return x0 + (v - 55) / 90 * (x1 - x0)
    vs = np.linspace(55, 145, 200)
    ys = yb - hgt * np.exp(-((vs - 100) / 15) ** 2 / 2)
    rev = ease_out(clamp(tl / 0.45))
    cut = 55 + 90 * rev
    m = vs <= cut
    curve = np.concatenate([np.stack([X(vs[m]), ys[m]], 1), [[X(vs[m][-1]), yb], [x0, yb]]]).astype(np.float32)
    paper_layer(a, poly_mask([curve]), (0.27, 0.50, 0.78), depth=2.5, tex=1)
    base = np.array([[x0 - 20, yb], [x1 + 20, yb], [x1 + 20, yb + 16], [x0 - 20, yb + 16]], np.float32)
    paper_layer(a, poly_mask([base]), (0.95, 0.92, 0.85), depth=1.5, tex=0)
    for v in (70, 85, 100, 115, 130):
        put_text(a, str(v), (X(v), yb + 70), 40, (0.85, 0.88, 0.95), anchor="mm", alpha=rev)
    # average marker
    if tl > 0.25:
        al = clamp((tl - 0.25) / 0.2)
        for yy in range(int(yb - hgt - 40), int(yb), 26):
            cv2.line(a, (int(X(100)), yy), (int(X(100)), yy + 13), (0.95, 0.95, 0.95), 3, cv2.LINE_AA)
        put_text(a, "AVERAGE 100", (X(100), yb - hgt - 80), 40, (0.95, 0.95, 0.95), anchor="mm", alpha=al)
    # moving pin to 75
    u = ease(clamp((tl - 0.30) / 0.5))
    v = lerp(100, 75, u)
    if tl > 0.3:
        shade = np.concatenate([np.stack([X(vs[vs <= v]), ys[vs <= v]], 1), [[X(v), yb], [x0, yb]]]).astype(np.float32)
        paper_layer(a, poly_mask([shade]), (0.90, 0.28, 0.22), depth=0.5, tex=2, alpha=0.85)
        yv = yb - hgt * math.exp(-((v - 100) / 15) ** 2 / 2)
        pin = [ellipse_pts(X(v), yv - 70, 30, 30, 30), np.array([[X(v) - 18, yv - 58], [X(v) + 18, yv - 58], [X(v), yv - 6]], np.float32)]
        paper_layer(a, poly_mask(pin), (0.98, 0.96, 0.9), depth=2.5, tex=0)
    num = int(round(v)) if tl > 0.3 else 100
    tm = text_mask(f"IQ {num}", 190, W / 2, H * 0.115)
    paper_layer(a, tm, (0.98, 0.83, 0.25) if num <= 76 else (0.95, 0.95, 0.92), depth=2.0, tex=0)
    return camera(a, 1.0 + 0.04 * tl / d)


# =============== 10. holographic point-cloud brain ===============
def _cloud():
    if "cloud" not in _cache:
        r = np.random.default_rng(1)
        n = 16000
        th = r.uniform(0, np.pi, n)
        ph = r.uniform(0, 2 * np.pi, n)
        side = np.where(r.random(n) < 0.5, -1, 1)
        rr = 1 + 0.05 * np.sin(11 * th) * np.sin(9 * ph) + 0.03 * np.sin(23 * ph + 3 * th)
        x = 0.36 * np.sin(th) * np.cos(ph) * rr
        y = 0.40 * np.cos(th) * rr
        z = 0.58 * np.sin(th) * np.sin(ph) * rr
        x = np.abs(x) * side + side * 0.04
        y = np.where(y > 0.2, 0.2 + (y - 0.2) * 0.6, y)  # flatten base
        m = r.random(n) < 0.12  # cerebellum
        x[m] = r.normal(0, 0.16, m.sum())
        y[m] = 0.30 + np.abs(r.normal(0, 0.06, m.sum()))
        z[m] = -0.42 + r.normal(0, 0.08, m.sum())
        _cache["cloud"] = np.stack([x, y, z], 1).astype(np.float32)
    return _cache["cloud"]


def holo(tl, d, o):
    gold = o["tone"] == "gold"
    col = np.array([1.0, 0.76, 0.32] if gold else [0.35, 0.85, 1.0], np.float32)
    P = _cloud()
    ang = 0.9 * tl + (0.6 if gold else -0.4)
    ca, sa = math.cos(ang), math.sin(ang)
    x = P[:, 0] * ca + P[:, 2] * sa
    z = -P[:, 0] * sa + P[:, 2] * ca
    y = P[:, 1]
    tilt = 0.35
    y2 = y * math.cos(tilt) - z * math.sin(tilt)
    z2 = y * math.sin(tilt) + z * math.cos(tilt)
    f = 1500 / (z2 + 3.0)
    sx = (W / 2 + x * f * 1.15).astype(np.int32)
    sy = (H * 0.42 + y2 * f * 1.15).astype(np.int32)
    ok = (sx > 0) & (sx < W - 1) & (sy > 0) & (sy < H - 1)
    depth = np.clip(1.2 - (z2 + 0.6) / 1.2, 0.25, 1.2)
    scan = H * 0.42 + math.sin(tl * 2.2) * 330
    hot = np.exp(-((sy - scan) / 18.0) ** 2) * 2.0
    inten = (depth * 1.1 + hot * 2.5)[ok]
    acc = np.zeros((H, W), np.float32)
    for ddx, ddy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        np.add.at(acc, (np.minimum(sy[ok] + ddy, H - 1), np.minimum(sx[ok] + ddx, W - 1)), inten * 0.5)
    acc = np.clip(cv2.GaussianBlur(acc, (0, 0), 0.9), 0, 1.6)
    a = np.zeros((H, W, 3), np.float32) + np.array([0.01, 0.015, 0.03], np.float32)
    lay = acc[..., None] * col
    a += lay
    glow_add(a, lay, sigma=20, gain=1.4)
    cv2.line(a, (60, int(scan)), (W - 60, int(scan)), tuple(float(c) for c in col * 0.6), 2, cv2.LINE_AA)
    draw_brackets(a, col * 0.8, margin=60, L=80, w=3, alpha=0.9)
    # rotating dashed ring
    for k in range(36):
        a0 = k * 10 + tl * 40
        cv2.ellipse(a, (W // 2, int(H * 0.42)), (470, 470), 0, a0, a0 + 5, tuple(float(c) for c in col * 0.5), 3, cv2.LINE_AA)
    put_text(a, "3D BRAIN SCAN", (90, 160), 34, tuple(col), alpha=0.85)
    put_text(a, f"{int(40 + tl * 23) % 100:02d}.{int(tl * 97) % 100:02d}", (W - 90, 160), 34, tuple(col), anchor="ra", alpha=0.85)
    if not gold and tl > 2.4:  # "andaaza nahi" — the scan can't read capability
        fl = 0.5 + 0.5 * math.sin(tl * 30)
        a *= (1 + 0.25 * fl * np.array([0.8, -0.4, -0.5], np.float32))
    if gold:  # god rays
        b = np.clip(a - 0.25, 0, None)
        acc3 = np.zeros((H // 2, W // 2, 3), np.float32)
        for i in range(1, 9):
            z = 1 + i * 0.035
            M = cv2.getRotationMatrix2D((W / 2, H * 0.42), 0, z)
            acc3 += cv2.warpAffine(cv2.resize(b, (W // 2, H // 2)), M * np.float32([[1, 1, 0.5], [1, 1, 0.5]]), (W // 2, H // 2)).astype(np.float32) * (0.9 ** i)
        a += cv2.resize(acc3, (W, H)) * 0.35
    return camera(a, 1.0 + 0.05 * tl / d)


# =============== 11. paper brain assembling (adapt) ===============
def _brain_side(cx, cy, sc):
    th = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    r = 1 + 0.018 * np.sin(th * 17) + 0.06 * np.cos(th * 2)
    x = 380 * np.cos(th) * r
    y = 270 * np.sin(th) * r
    y = np.where(y > 0, y * 0.85, y)
    return np.stack([cx + x * sc, cy + y * sc], 1).astype(np.float32)


def assemble(tl, d, o):
    a = rays_bg((0.97, 0.90, 0.78), tl, n=20, strength=0.045)
    cx, cy = W / 2, H * 0.40
    outline = _brain_side(cx, cy, 1.0)
    cere = ellipse_pts(cx + 190, cy + 200, 150, 85, 60, rot=-0.25, wob=0.03, wf=11)
    stem = np.array([[cx + 70, cy + 180], [cx + 130, cy + 190], [cx + 110, cy + 400], [cx + 60, cy + 400]], np.float32)
    # glow behind once assembled
    done = ease(clamp((tl - 1.6) / 1.0))
    if done > 0:
        g = np.exp(-(RAD_C / (0.35 + 0.1 * done)) ** 2)[..., None] * np.array([1.0, 0.8, 0.4], np.float32) * 0.55 * done
        a += g
    r = np.random.default_rng(12)
    nP = 12
    pieces = []
    for k in range(nP):
        a0 = -np.pi + k * 2 * np.pi / nP
        a1 = a0 + 2 * np.pi / nP
        th = np.linspace(a0, a1, 24)
        rb = 1 + 0.018 * np.sin(th * 17) + 0.06 * np.cos(th * 2)
        yb_ = 270 * np.sin(th) * rb
        yb_ = np.where(yb_ > 0, yb_ * 0.85, yb_)
        arc = np.stack([cx + 380 * np.cos(th) * rb, cy + yb_], 1)
        poly = np.concatenate([[[cx, cy]], arc]).astype(np.float32)
        st = 0.05 + 0.07 * k
        u = ease_out(clamp((tl - st) / 0.8))
        dirr = r.uniform(0, 2 * np.pi)
        dist = (1 - u) * r.uniform(900, 1300)
        rot = (1 - u) * r.uniform(-2, 2)
        pc = poly.mean(0)
        pieces.append((xform(poly, pc[0], pc[1], 1, rot, math.cos(dirr) * dist, math.sin(dirr) * dist), k))
    for poly, k in pieces:
        shade = 0.93 + 0.05 * ((k * 7) % 3) / 2
        paper_layer(a, poly_mask([poly]), (0.92 * shade, 0.58 * shade, 0.60 * shade), depth=2.2, tex=k % 3, shadow=0.45)
    u2 = back_out(clamp((tl - 0.9) / 0.5))
    if u2 > 0:
        paper_layer(a, poly_mask([xform(cere, cx + 190, cy + 200, u2), xform(stem, cx + 95, cy + 190, u2)]), (0.85, 0.50, 0.52), depth=1.8, tex=1)
    fuse = ease(clamp((tl - 1.55) / 0.35))
    if fuse > 0:  # pieces fuse into one solid brain
        paper_layer(a, poly_mask([outline]), (0.92, 0.60, 0.62), depth=2.4, tex=1, alpha=fuse, shadow=0.45)
    if tl > 1.65:  # folds draw on
        q = clamp((tl - 1.65) / 1.0)
        gy = np.zeros((H, W), np.uint8)
        rr = np.random.default_rng(4)
        for k in range(44):
            px, py = cx + rr.uniform(-340, 340), cy + rr.uniform(-220, 180)
            ang = rr.uniform(0, 2 * math.pi)
            pts = [(px, py)]
            nstep = int(16 * q)
            for _ in range(nstep):
                ang += rr.normal(0, 0.45)
                px += 20 * math.cos(ang)
                py += 20 * math.sin(ang)
                pts.append((px, py))
            if len(pts) > 1:
                cv2.polylines(gy, [np.array(pts, np.int32)], False, 255, 9, cv2.LINE_AA)
        inner = poly_mask([_brain_side(cx, cy, 0.93)])
        gy = cv2.bitwise_and(gy, inner)
        paper_layer(a, gy, (0.72, 0.40, 0.44), depth=0.4, tex=2, edge=False, shadow=0.25)
    return camera(a, 1.0 + 0.06 * tl / d)


GENS = dict(disintegrate=disintegrate, map=map_scene, agecard=agecard, question=question, couple=couple,
            paperbrain=paperbrain, hourglass=hourglass, neural=neural, iq=iq, holo=holo, assemble=assemble)
