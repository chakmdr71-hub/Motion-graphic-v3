"""Original animated scenes (paper-cut / blueprint motion graphics)."""
import math

import cv2
import numpy as np

from edl import CYAN, GOLD, H, RED, W, WHITE
from fx import (F_BLACK, F_MONO, back_out, bloom, clamp, ease, ease_in, ease_out, glow_add, lerp, line, paper_bg,
                paper_layer, poly_mask, put_text, red_x, rrect, stroke_poly, text_mask, blit_mask, vgrad)

# ======================================================================
# 1. MAP — India (stylised outline) -> zoom to Kolkata on the Hooghly
# ======================================================================
INDIA = [(74.5, 37.0), (75.9, 36.6), (77.8, 35.5), (78.3, 34.3), (79.5, 32.5), (78.9, 31.2), (80.2, 30.2), (81.1, 30.0),
         (83.0, 29.0), (84.5, 27.6), (86.5, 27.0), (88.1, 27.9), (88.8, 27.3), (89.8, 26.8), (92.0, 26.9), (94.5, 28.3),
         (96.2, 29.2), (97.3, 28.2), (97.0, 27.0), (95.3, 26.1), (94.6, 24.4), (93.6, 23.6), (93.2, 22.2), (92.6, 22.0),
         (92.3, 23.6), (91.8, 24.2), (91.6, 25.1), (89.9, 25.3), (89.8, 26.0), (88.8, 26.3), (88.1, 25.6), (88.6, 24.6),
         (88.9, 24.0), (88.7, 23.3), (89.0, 22.1), (88.5, 21.6), (87.6, 21.6), (87.0, 21.3), (86.6, 20.6), (85.6, 19.8),
         (84.8, 19.2), (83.6, 18.1), (82.3, 17.0), (81.5, 16.3), (80.3, 15.5), (80.2, 13.6), (80.3, 13.0), (79.9, 11.6),
         (79.8, 10.4), (79.2, 10.2), (78.4, 9.2), (77.5, 8.1), (76.9, 8.6), (76.3, 9.6), (75.8, 11.3), (74.9, 12.8),
         (74.4, 14.4), (73.8, 15.8), (73.3, 17.2), (72.9, 18.8), (72.8, 20.4), (72.6, 21.4), (72.3, 22.2), (71.0, 20.8),
         (70.1, 21.0), (69.0, 22.3), (68.6, 23.0), (68.2, 23.7), (69.6, 24.3), (71.0, 24.4), (70.6, 25.7), (69.6, 26.6),
         (70.4, 27.8), (71.6, 28.0), (72.9, 29.8), (73.9, 30.2), (74.5, 31.0), (74.6, 32.4), (75.3, 32.9), (74.0, 33.6),
         (73.9, 34.4), (74.3, 35.3), (73.6, 36.1), (74.5, 37.0)]
HOOGHLY = [(88.10, 24.45), (88.22, 24.1), (88.27, 23.62), (88.40, 23.25), (88.41, 22.95), (88.36, 22.75), (88.335, 22.58),
           (88.24, 22.45), (88.12, 22.25), (88.06, 22.02), (88.10, 21.78), (88.05, 21.60)]
KOL = (88.34, 22.585)
# neighbouring land (Pakistan, Nepal, China, Bangladesh, Myanmar) so only real sea stays blue
NEIGH = [(50, 45), (110, 45), (110, 14), (98.5, 14.5), (97.6, 16.5), (95.2, 15.9), (94.3, 17.3), (94.1, 19.0), (93.1, 20.2),
         (92.3, 20.8), (91.9, 22.0), (91.4, 22.8), (90.6, 22.6), (90.2, 21.9), (89.5, 21.8), (89.0, 22.1), (86.0, 24.5),
         (75.0, 24.5), (68.2, 23.7), (67.3, 24.5), (66.6, 25.4), (64.5, 25.2), (61.6, 25.2), (57.3, 25.8), (50, 26.5)]


def _proj(pts, k, clon, clat, cy=H * 0.47):
    p = np.asarray(pts, np.float32)
    x = W / 2 + (p[:, 0] - clon) * k
    y = cy - (p[:, 1] - clat) * k * 1.08
    return np.stack([x, y], 1)


def map_scene(tl, d):
    ocean = vgrad((0.10, 0.20, 0.27), (0.06, 0.12, 0.17), 0)
    # faint lat/long grid
    z = ease(clamp((tl - 0.25) / 1.15))
    k = lerp(30.0, 230.0, z ** 1.3)
    clon, clat = lerp(81.5, KOL[0], ease(clamp((tl - 0.15) / 1.2))), lerp(22.8, KOL[1], ease(clamp((tl - 0.15) / 1.2)))
    for lon in range(66, 100, 2):
        x = W / 2 + (lon - clon) * k
        if -5 < x < W + 5:
            line(ocean, (x, 0), (x, H), (0.25, 0.40, 0.48), 1, 0.35)
    for lat in range(6, 40, 2):
        y = H * 0.47 - (lat - clat) * k * 1.08
        if -5 < y < H + 5:
            line(ocean, (0, y), (W, y), (0.25, 0.40, 0.48), 1, 0.35)
    a = ocean.copy()
    land = _proj(INDIA, k, clon, clat)
    paper_layer(a, poly_mask([_proj(NEIGH, k, clon, clat)]), (0.36, 0.38, 0.36), depth=0.8, tex=0, shadow=0.35)
    # layered paper: a darker under-layer offset, then the cream sheet
    paper_layer(a, poly_mask([land + [10, 14]]), (0.55, 0.42, 0.28), depth=1.4, tex=2, shadow=0.5)
    paper_layer(a, poly_mask([land]), (0.91, 0.85, 0.72), depth=1.0, tex=1, shadow=0.35)
    # river draws on as we zoom
    riv = _proj(HOOGHLY, k, clon, clat)
    rp = ease_out(clamp((tl - 0.45) / 0.8))
    stroke_poly(a, riv, (0.22, 0.52, 0.70), w=max(3, int(k / 22)), prog=rp)
    # INDIA label fades as we dive in
    ia = 1 - ease(clamp((tl - 0.35) / 0.4))
    if ia > 0:
        c = _proj([(79.0, 22.5)], k, clon, clat)[0]
        put_text(a, "INDIA", c[0], c[1], 96, (0.45, 0.33, 0.22), alpha=ia * 0.85, shadow=0.0, track=18)
    # pin drop
    pc = _proj([KOL], k, clon, clat)[0]
    pp = clamp((tl - 0.12) / 0.3)
    if pp > 0:
        yoff = -260 * (1 - ease_in(pp)) if pp < 1 else 0
        sq = 1 + 0.25 * math.exp(-max(0, tl - 0.42) * 14) * (pp >= 1)
        # ripple
        if tl > 0.42:
            rr = (tl - 0.42) * 260
            ov = np.zeros((H, W), np.float32)
            cv2.circle(ov, (int(pc[0]), int(pc[1])), int(rr), 1.0, 4, cv2.LINE_AA)
            al = max(0.0, 1 - (tl - 0.42) / 0.8)
            a += ov[..., None] * np.asarray(RED, np.float32) * al
        _pin(a, pc[0], pc[1] + yoff, 1.0 / sq)
    la = ease_out(clamp((tl - 0.38) / 0.25))
    if la > 0:
        lx = min(pc[0] + 50, W - 420)
        rrect(a, lx, pc[1] - 150, lx + 360 * la, pc[1] - 70, (0.08, 0.09, 0.10), 0.85, 10)
        put_text(a, "KOLKATA", lx + 20, pc[1] - 110, 56, WHITE, alpha=la, anchor="lm", shadow=0.0)
    ra = ease_out(clamp((tl - 1.0) / 0.3))
    if ra > 0:
        c = _proj([(88.02, 22.25)], k, clon, clat)[0]
        put_text(a, "HOOGHLY NADI", c[0] - 30, c[1] + 60, 36, (0.75, 0.90, 1.0), font=F_MONO, alpha=ra, rot=62, shadow=0.4)
    return a


def _pin(a, x, y, s=1.0):
    r = 34 * s
    m = np.zeros((H, W), np.uint8)
    circ = [(x + r * math.cos(t), y - 2.3 * r + r * math.sin(t)) for t in np.linspace(-math.pi * 0.25 + math.pi, math.pi * 2.25, 40)]
    paper_layer(a, poly_mask([[(x, y)] + circ]), RED, depth=1.2, tex=0, shadow=0.5)
    paper_layer(a, poly_mask([[(x + 12 * s * math.cos(t), y - 2.3 * r + 12 * s * math.sin(t)) for t in np.linspace(0, 6.28, 24)]]), WHITE, depth=0.2)


# ======================================================================
# 2. NUT-BOLT — "aam nut-bolt ki jagah" -> crossed out
# ======================================================================
def _hex(cx, cy, r, rot=0.0):
    return [(cx + r * math.cos(rot + k * math.pi / 3), cy + r * math.sin(rot + k * math.pi / 3)) for k in range(6)]


def _bolt_polys(cx, cy, s, rot):
    c, sn = math.cos(rot), math.sin(rot)

    def R(p):
        return [(cx + (x * c - y * sn) * s, cy + (x * sn + y * c) * s) for x, y in p]
    head = R([(-95, -260), (95, -260), (95, -170), (-95, -170)])
    shank = R([(-48, -170), (48, -170), (48, 240), (-48, 240)])
    threads = [R([(-52, yy), (52, yy - 14), (52, yy - 4), (-52, yy + 10)]) for yy in range(-40, 236, 30)]
    return head, shank, threads


def nutbolt(tl, d):
    a = vgrad((0.15, 0.16, 0.18), (0.07, 0.075, 0.085), 2)
    # faint rivet-row texture in background
    yy = 1560
    for row in range(4):
        pts = [(70 + col * 118 + (row % 2) * 59, yy + row * 92) for col in range(9)]
        m = np.zeros((H, W), np.uint8)
        for x, y in pts:
            cv2.circle(m, (int(x), int(y)), 26, 255, -1, cv2.LINE_AA)
        paper_layer(a, m, (0.24, 0.25, 0.27), depth=0.8, tex=0, shadow=0.45)
    # title
    ta = ease_out(clamp(tl / 0.25))
    put_text(a, "AAM", 540, 360, 74, (0.75, 0.75, 0.75), alpha=ta, track=14)
    put_text(a, "NUT-BOLT", 540, 480, 150, WHITE, alpha=ta, scale=lerp(1.15, 1.0, ease_out(tl / 0.3)))
    # icons pop in
    ps = back_out(clamp((tl - 0.05) / 0.35))
    drop = ease_in(clamp((tl - 1.75) / 0.6))
    shake = 6 * math.sin(tl * 70) * math.exp(-max(0, tl - 1.0) * 8) * (tl > 0.95)
    if ps > 0:
        bx, by = 340 + shake, 1010 + drop * 900
        head, shank, threads = _bolt_polys(bx, by, 0.95 * ps, math.radians(-14 + 6 * math.sin(tl * 2)) + drop * 0.8)
        steel = (0.66, 0.68, 0.71)
        paper_layer(a, poly_mask([shank]), (0.56, 0.58, 0.61), depth=1.3, tex=1, shadow=0.55)
        for th in threads:
            paper_layer(a, poly_mask([th]), (0.42, 0.44, 0.47), depth=0.2, tex=1, shadow=0.2)
        paper_layer(a, poly_mask([head]), steel, depth=1.3, tex=1, shadow=0.55)
        nx, ny = 760 - shake, 1040 + drop * 900
        nut = _hex(nx, ny, 150 * ps, math.radians(10 + 40 * tl) - drop)
        m = poly_mask([nut])
        cv2.circle(m, (int(nx), int(ny)), int(62 * ps), 0, -1, cv2.LINE_AA)
        paper_layer(a, m, steel, depth=1.4, tex=2, shadow=0.55)
        m2 = np.zeros((H, W), np.uint8)
        cv2.circle(m2, (int(nx), int(ny)), int(62 * ps), 255, 10, cv2.LINE_AA)
        paper_layer(a, m2, (0.45, 0.47, 0.50), depth=0.0)
    # red cross over both, starts on "jagah" (25.0 -> tl 1.0)
    xp = clamp((tl - 0.98) / 0.32)
    if xp > 0:
        red_x(a, 540, 1020, 330, xp, RED, 34)
        if xp >= 1:
            line(a, (230, 482), (850, 482), RED, 16, 1.0)
    na = back_out(clamp((tl - 1.45) / 0.25))
    if na > 0:
        put_text(a, "NAHI!", 540, 1430, 150, RED, scale=na, glow=0.25)
    return a


# ======================================================================
# 3. RIVET COOLING — cross-section: hot rivet cools, shrinks, clamps plates
# ======================================================================
def rivetcool(tl, d):
    a = paper_bg((0.08, 0.17, 0.30), 0)
    for x in range(0, W, 54):
        line(a, (x, 0), (x, H), (0.30, 0.45, 0.62), 1, 0.30)
    for y in range(0, H, 54):
        line(a, (0, y), (W, y), (0.30, 0.45, 0.62), 1, 0.30)
    cool = ease(clamp((tl - 0.35) / 1.9))           # 0 hot -> 1 cold
    clampp = ease_out(clamp((tl - 2.55) / 0.9))     # plates pulled together
    gap = 26 * (1 - clampp)
    cx = 540
    top_y0, top_y1 = 880 - gap / 2 - 120, 880 - gap / 2
    bot_y0, bot_y1 = 880 + gap / 2, 880 + gap / 2 + 120
    px0, px1 = 110, 970
    plate_col = (0.62, 0.66, 0.70)
    for (y0, y1, sd) in ((top_y0, top_y1, 0), (bot_y0, bot_y1, 1)):
        # plate with hole cut out (the rivet fills it)
        m = poly_mask([[(px0, y0), (px1, y0), (px1, y1), (px0, y1)]])
        m[int(y0):int(y1) + 1, cx - 50:cx + 51] = 0
        paper_layer(a, m, plate_col, depth=1.2, tex=1 + sd, shadow=0.5)
        # section hatching
        hat = np.zeros((H, W), np.float32)
        for x in range(px0 - 100, px1, 22):
            cv2.line(hat, (x, int(y1)), (x + int(y1 - y0), int(y0)), 1.0, 2, cv2.LINE_AA)
        hat *= (m.astype(np.float32) / 255.0)
        a *= (1 - 0.35 * hat)[..., None]
    # rivet: shank + two domed heads
    hot = np.array([1.0, 0.42, 0.08], np.float32)
    cold = np.array([0.50, 0.53, 0.57], np.float32)
    rc = hot * (1 - cool) + cold * cool
    sh_w = 46 - 4 * clampp
    shank = [(cx - sh_w, top_y0 - 4), (cx + sh_w, top_y0 - 4), (cx + sh_w, bot_y1 + 4), (cx - sh_w, bot_y1 + 4)]
    headT = [(cx + 120 * math.cos(t), top_y0 + 4 - 75 * math.sin(t)) for t in np.linspace(0, math.pi, 40)]
    headB = [(cx + 120 * math.cos(t), bot_y1 - 4 + 75 * math.sin(t)) for t in np.linspace(0, math.pi, 40)]
    rm = poly_mask([shank, headT, headB])
    before = a.copy()
    paper_layer(a, rm, tuple(rc), depth=1.3, tex=2, shadow=0.55)
    if cool < 1:
        glow = np.zeros_like(a)
        glow += (rm.astype(np.float32) / 255.0)[..., None] * hot * (1 - cool)
        glow_add(a, glow, 40, 1.6 * (1 - cool))
    # steam wisps while cooling
    if 0.3 < tl < 3.0:
        ov = np.zeros((H, W), np.float32)
        for j in range(10):
            ph = (tl * 0.6 + j / 10) % 1.0
            x0 = cx - 70 + (j * 37) % 140 + 30 * math.sin(ph * 5 + j)
            y0 = top_y0 - 90 - ph * 260
            cv2.circle(ov, (int(x0), int(y0)), int(18 + 40 * ph), float(1 - ph), -1, cv2.LINE_AA)
        ov = cv2.GaussianBlur(ov, (0, 0), 18)
        al = clamp((tl - 0.3) / 0.4) * (1 - clamp((tl - 2.4) / 0.6))
        a += ov[..., None] * 0.30 * al
    # temperature readout
    temp = int(lerp(1000, 40, cool))
    rrect(a, 700, 1180, 1000, 1270, (0.04, 0.07, 0.12), 0.85, 12)
    tc = tuple(rc * 0.6 + 0.4) if cool < 0.98 else CYAN
    put_text(a, f"~{temp}°C", 850, 1225, 46, tc, font=F_MONO, shadow=0.0)
    # compression arrows + labels
    if clampp > 0:
        al = clamp((tl - 2.55) / 0.25)
        for sgn, yb in ((1, top_y0 - 175), (-1, bot_y1 + 175)):
            y0 = yb - sgn * 60 * (1 - clampp)
            y1 = y0 + sgn * 70
            line(a, (cx, y0), (cx, y1), GOLD, 10, al)
            line(a, (cx - 28, y1 - sgn * 30), (cx, y1), GOLD, 10, al)
            line(a, (cx + 28, y1 - sgn * 30), (cx, y1), GOLD, 10, al)
    la = ease_out(clamp((tl - 0.15) / 0.3))
    if la > 0:
        for txt, y, x in (("PLATE 1", (top_y0 + top_y1) / 2, 160), ("PLATE 2", (bot_y0 + bot_y1) / 2, 160)):
            put_text(a, txt, x, y, 30, (0.10, 0.12, 0.15), font=F_MONO, alpha=la, anchor="lm", shadow=0.0)
        put_text(a, "RIVET", cx + 150, top_y0 - 120, 34, WHITE, font=F_MONO, alpha=la, anchor="lm", shadow=0.3)
        line(a, (cx + 145, top_y0 - 110), (cx + 60, top_y0 - 40), WHITE, 3, la)
    # headline
    rrect(a, 60, 250, 60 + 14, 330, GOLD, 1.0, 4)
    _typed(a, "05 · THANDA HOTE HI", tl - 0.2, 95, 290, 50, GOLD)
    _typed(a, "RIVET SIKUDTA HAI", tl - 1.3, 95, 370, 50, WHITE)
    pa = back_out(clamp((tl - 2.85) / 0.3))
    if pa > 0:
        put_text(a, "= MAZBOOT PAKAD", 540, 1460, 92, GOLD, scale=pa, glow=0.25)
    return a


def _typed(a, text, tl, x, y, size, col, cps=22.0):
    if tl <= 0:
        return a
    n = min(len(text), int(tl * cps) + 1)
    put_text(a, text[:n], x, y, size, col, font=F_MONO, anchor="lm", shadow=0.4)
    if n < len(text) or (tl * 2.5) % 1 < 0.6:
        cw = text_mask(text[:n], size, F_MONO).shape[1] - 2 * (int(size * 0.35) + 4) if n else 0
        rrect(a, x + cw + 10, y - size * 0.45, x + cw + 10 + size * 0.5, y + size * 0.45, col, 0.9, 2)
    return a


# ======================================================================
# 4. NO PILLAR — side elevation of a balanced cantilever over the river
# ======================================================================
def _bridge_lines():
    deck = 1150
    top = [(40, 1100), (250, 700), (430, 965), (650, 965), (830, 700), (1040, 1100)]
    T = np.array(top, np.float32)

    def top_y(x):
        return float(np.interp(x, T[:, 0], T[:, 1]))
    segs = []
    xs = list(range(40, 1041, 30))
    for k, x in enumerate(xs[:-1]):
        x2 = xs[k + 1]
        if k % 2 == 0:
            segs.append(((x, deck), (x2, top_y(x2))))
        else:
            segs.append(((x, top_y(x)), (x2, deck)))
        segs.append(((x2, deck), (x2, top_y(x2))))
    return top, deck, segs


def pillar(tl, d):
    a = vgrad((0.98, 0.70, 0.42), (0.80, 0.44, 0.30), 0)
    # sun
    ov = np.zeros((H, W), np.float32)
    cv2.circle(ov, (760, 560), 120, 1.0, -1, cv2.LINE_AA)
    glow_add(a, ov[..., None] * np.array([1.0, 0.85, 0.55], np.float32), 60, 0.8)
    a = a * (1 - ov[..., None] * 0.6) + ov[..., None] * np.array([1.0, 0.92, 0.70], np.float32) * 0.6
    # river
    river = poly_mask([[(0, 1240), (W, 1240), (W, H), (0, H)]])
    paper_layer(a, river, (0.16, 0.32, 0.40), depth=0.6, tex=1)
    for k in range(9):
        y = 1290 + k * 70
        pts = [(x, y + 8 * math.sin(x / 60 + tl * 3 + k)) for x in range(0, W + 40, 40)]
        stroke_poly(a, pts, (0.35, 0.55, 0.62), w=3, alpha=0.5)
    # banks
    paper_layer(a, poly_mask([[(0, 1180), (190, 1180), (260, 1300), (0, 1300)]]), (0.30, 0.22, 0.17), depth=1.0, tex=2)
    paper_layer(a, poly_mask([[(W, 1180), (890, 1180), (820, 1300), (W, 1300)]]), (0.30, 0.22, 0.17), depth=1.0, tex=2)
    # steamer sails under the span
    sx = lerp(-160, 1240, tl / d)
    boat = [(sx - 110, 1255), (sx + 110, 1255), (sx + 80, 1300), (sx - 90, 1300)]
    cab = [(sx - 60, 1215), (sx + 40, 1215), (sx + 40, 1255), (sx - 60, 1255)]
    fun = [(sx - 15, 1170), (sx + 5, 1170), (sx + 5, 1215), (sx - 15, 1215)]
    paper_layer(a, poly_mask([boat, cab, fun]), (0.12, 0.10, 0.10), depth=0.8, tex=0)
    # bridge draws on
    top, deck, segs = _bridge_lines()
    dp = ease_out(clamp(tl / 0.9))
    dark = (0.12, 0.11, 0.12)
    stroke_poly(a, [(40, deck), (1040, deck)], dark, w=12, prog=dp)
    stroke_poly(a, top, dark, w=12, prog=dp)
    ns = int(len(segs) * dp)
    for s in segs[:ns]:
        line(a, s[0], s[1], dark, 5, 1.0)
    # towers / piers on the banks
    for x in (250, 830):
        paper_layer(a, poly_mask([[(x - 34, 1150), (x + 34, 1150), (x + 44, 1320), (x - 44, 1320)]]), (0.25, 0.22, 0.22),
                    depth=1.0, alpha=dp)
    # ghost pillar in the middle
    ga = ease_out(clamp((tl - 0.92) / 0.3))
    if ga > 0:
        pts = [(505, 1155), (575, 1155), (575, 1500), (505, 1500), (505, 1155)]
        fade = 1 - clamp((tl - 2.9) / 0.35)
        stroke_poly(a, pts, WHITE, w=6, alpha=ga * fade, dash=18)
        put_text(a, "?", 540, 1330, 120, WHITE, alpha=ga * fade * (1 - clamp((tl - 2.48) / 0.1)), shadow=0.3)
    xp = clamp((tl - 2.45) / 0.3)
    if xp > 0:
        red_x(a, 540, 1330, 120, xp, RED, 26, alpha=1 - clamp((tl - 3.0) / 0.25))
    # labels
    put_text(a, "HOOGHLY NADI", 540, 1720, 44, (0.80, 0.92, 0.98), font=F_MONO, alpha=ease_out(clamp((tl - 0.3) / 0.3)), shadow=0.3)
    _typed(a, "NADI KE BEECH-BEECH", tl - 0.85, 90, 300, 50, (0.12, 0.10, 0.10))
    pa = back_out(clamp((tl - 2.5) / 0.28))
    if pa > 0:
        put_text(a, "KOI PILLAR NAHI", 540, 430, 104, RED, scale=pa, shadow=0.35)
    return a


GENS = {"map": map_scene, "nutbolt": nutbolt, "rivetcool": rivetcool, "pillar": pillar}
