"""Main compositor: footage + original scenes + text + VFX -> silent video.
Usage: python3 render.py OUT.mp4 [scale] [t_start t_end]
"""
import sys, math, subprocess, random
import numpy as np, cv2
sys.path.insert(0, "/home/user/Motion-graphic-v3/kdoc/scripts")
from shots import SHOTS, SRC, U
from scenes import GFX
from textfx import TextEvent, day_counter, AQUA, AMBER, RED, GREEN, WHITE, ease_io, ease_out
from timeline import TEXTS

W, H, FPS = 1080, 1920, 30
TOTAL = 72.0

# ------------------------------------------------------------------ watermark removal
# 'Veo' text (all clips) + 4-point sparkle (some clips): masked and inpainted
# on every decoded frame, before camera moves, so framing is preserved.
# 'Veo' text: inpainted with its exact mask (bottom-right, all clips).
# Sparkle star: tracked per frame (template match around last position; it drifts
# with the scene in some clips) and inpainted with a star-shaped mask.
_MD = "/home/user/Motion-graphic-v3/kdoc/assets/masks/"
VEO_M = cv2.dilate((cv2.imread(_MD + "veo_720.png", 0) > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
STAR_TPL = np.load(_MD + "star_tpl.npy")
STAR_CLIPS = {"darktunnel", "pipecut", "sewermerge", "plantreveal", "grit", "bubbles", "uv", "lab",
              "weir", "sludgetanks", "papercut", "goldenriver", "clarifier"}
_t = np.linspace(0, 2 * np.pi, 240)
def _star_patch(r=27, pad=6):
    n = 2 * (r + pad) + 1; m = np.zeros((n, n), np.uint8)
    pts = np.stack([r + pad + r * np.cos(_t) ** 3, r + pad + r * np.sin(_t) ** 3], 1).astype(np.int32)
    cv2.fillPoly(m, [pts], 1); return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=3)
STAR_P = _star_patch()
def _hpf(x): return x - cv2.GaussianBlur(x, (0, 0), 5)
def _inpaint_at(img, mask_full, pad=24, regrain=False):
    ys, xs = np.where(mask_full)
    y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad); x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad)
    sub = cv2.inpaint(np.ascontiguousarray(img[y0:y1, x0:x1]), mask_full[y0:y1, x0:x1], 7, cv2.INPAINT_TELEA).astype(np.float32)
    if regrain:
        # borrow fine texture from a neighbouring patch (left, else above) so the fill isn't smooth
        h, w = y1 - y0, x1 - x0
        dx = -w if x0 - w >= 0 else w
        donor = img[y0:y1, x0 + dx:x1 + dx].astype(np.float32) if 0 <= x0 + dx and x1 + dx <= img.shape[1] else img[max(0, y0 - h):y0, x0:x1].astype(np.float32)
        if donor.shape == sub.shape:
            hpd = donor - cv2.GaussianBlur(donor, (0, 0), 2.0)
            fm = cv2.GaussianBlur(mask_full[y0:y1, x0:x1].astype(np.float32), (0, 0), 2.0)[..., None]
            sub = sub + hpd * fm * 0.9
    img[y0:y1, x0:x1] = np.clip(sub, 0, 255).astype(np.uint8)
def clean_watermarks(fr_src, key):
    out = fr_src.copy()
    cx, cy, vx, vy = 600.0, 1160.0, 0.0, 0.0
    for k in range(len(out)):
        f = out[k]
        if key in STAR_CLIPS:
            px, py = cx + vx, cy + vy  # predicted
            g = f.mean(2).astype(np.float32)
            x0, y0 = max(0, int(px - 70)), max(0, int(py - 70))
            raw_reg = g[y0:min(1280, y0 + 140), x0:min(720, x0 + 140)]
            nx, ny = px, py; found = False
            if raw_reg.shape[0] > 70 and raw_reg.shape[1] > 70:
                reg = _hpf(raw_reg)
                r = cv2.matchTemplate(reg, STAR_TPL, cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(r)
                mx_, my_ = x0 + loc[0] + 30, y0 + loc[1] + 30
                d = math.hypot(mx_ - px, my_ - py)
                if (mx > 0.32 and d < 25) or (mx > 0.18 and d < 6):
                    nx, ny = mx_, my_; found = True
            if found: vx, vy = 0.8 * vx + 0.2 * (nx - cx), 0.8 * vy + 0.2 * (ny - cy)
            else: vx, vy = vx * 0.97, vy * 0.97
            cx, cy = nx, ny
            if cy < 1300 and cx < 760:
                m = np.zeros((1280, 720), np.uint8)
                h = STAR_P.shape[0] // 2
                ya, xa = int(round(cy)) - h, int(round(cx)) - h
                ys0, xs0 = max(0, ya), max(0, xa); ys1, xs1 = min(1280, ya + STAR_P.shape[0]), min(720, xa + STAR_P.shape[1])
                if ys1 > ys0 and xs1 > xs0:
                    m[ys0:ys1, xs0:xs1] = STAR_P[ys0 - ya:ys1 - ya, xs0 - xa:xs1 - xa]
                    _inpaint_at(f, m, regrain=True)
        _inpaint_at(f, VEO_M, regrain=True)
    return out
def upscale(f):
    big = cv2.resize(f, (W, H), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(big, (0, 0), 1.2)
    return cv2.addWeighted(big, 1.5, blur, -0.5, 0)

# ------------------------------------------------------------------ footage
_cache = {}
def load_shot(i):
    if i in _cache: return _cache[i]
    for k in list(_cache):
        if k < i - 1: del _cache[k]
    a, b, key, t0, cam, tr = SHOTS[i]
    d = b - a + 0.2
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", U + SRC[key], "-t", f"{d:.3f}",
           "-vf", f"fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 1280, 720, 3)
    fr = clean_watermarks(fr, key)
    fr = np.stack([upscale(f) for f in fr])
    _cache[i] = fr
    return fr

def camera(img, cam, p, t):
    if cam is None: return img
    e = ease_io(p)
    z, dx, dy, rot = 1.0, 0, 0, 0
    if cam == "pushin": z = 1.02 + 0.10 * e
    elif cam == "pullout": z = 1.14 - 0.10 * e
    elif cam == "drift": z = 1.08; dx = -40 + 80 * e
    elif cam == "rotate": z = 1.16; rot = -3 + 6 * e
    elif cam == "shake":
        z = 1.07 + 0.04 * e
        dx = 7 * math.sin(t * 37) + 4 * math.sin(t * 71); dy = 6 * math.sin(t * 43 + 1)
    Mx = cv2.getRotationMatrix2D((W / 2, H / 2), rot, z)
    Mx[0, 2] += dx; Mx[1, 2] += dy
    return cv2.warpAffine(img, Mx, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

# ------------------------------------------------------------------ grade
_x = np.arange(256, dtype=np.float32) / 255
_curve = np.clip(_x + 0.10 * np.sin((_x - 0.5) * math.pi) * (1 - abs(_x - 0.5) * 0) * 1.0, 0, 1)
LUT = (_curve * 255).astype(np.uint8)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.55 * (((xx - W / 2) / (W * 0.72)) ** 2 + ((yy - H / 2) / (H * 0.70)) ** 2)).clip(0.35, 1)[..., None]
_rng = np.random.default_rng(9)
GRAIN = [cv2.resize(_rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (W, H))[..., None] for _ in range(6)]

def grade(img, fidx, footage=True):
    f = img
    if footage:
        u8 = cv2.LUT(np.clip(f, 0, 255).astype(np.uint8), LUT).astype(np.float32)
        lum = u8.mean(2, keepdims=True)
        f = lum + (u8 - lum) * 1.12  # saturation
        # split tone: teal shadows, warm highlights
        sh = (1 - lum / 255) ** 2; hi = (lum / 255) ** 2
        f = f + sh * np.array([-6, 4, 10], np.float32) + hi * np.array([10, 4, -8], np.float32)
    f = f * VIG
    f = f + GRAIN[fidx % 6] * 3.5
    return f

# ------------------------------------------------------------------ transitions
def transition(f, kind, dt, prev_kind=None):
    """dt = seconds relative to the cut (negative = before)."""
    adt = abs(dt)
    if kind == "whip" and adt < 0.14:
        k = 1 - adt / 0.14
        sx = int((1 if dt < 0 else -1) * 260 * k * k)
        Mx = np.float32([[1, 0, sx], [0, 1, 0]])
        f = cv2.warpAffine(f, Mx, (W, H), borderMode=cv2.BORDER_REFLECT)
        ks = int(4 + 90 * k)
        f = cv2.blur(f, (ks, 1))
    elif kind == "zoomblur" and adt < 0.16:
        k = 1 - adt / 0.16
        acc = np.zeros_like(f)
        n = 5
        for j in range(n):
            z = 1 + (0.03 + 0.25 * k) * j / n + (0.15 * k if dt < 0 else 0)
            Mx = cv2.getRotationMatrix2D((W / 2, H / 2), 0, z)
            acc += cv2.warpAffine(f, Mx, (W, H), borderMode=cv2.BORDER_REFLECT)
        f = acc / n
    elif kind == "flash" and -0.06 < dt < 0.30:
        k = (1 - dt / 0.30) if dt >= 0 else (1 + dt / 0.06) * 0.6
        # warm light leak + white flash
        leak = np.exp(-(((xx - W * (0.2 + dt)) / 600) ** 2 + ((yy - H * 0.3) / 900) ** 2))[..., None]
        f = f + 255 * k * 0.85 + leak * np.array([255, 150, 60], np.float32) * k
    elif kind == "glitch" and adt < 0.12:
        k = 1 - adt / 0.12
        rnd = random.Random(int(dt * 1000))
        o = f.copy()
        d = int(30 * k)
        o[..., 0] = np.roll(f[..., 0], d, 1); o[..., 2] = np.roll(f[..., 2], -d, 1)
        for _ in range(int(10 * k) + 1):
            y = rnd.randrange(0, H - 80); h = rnd.randrange(10, 80)
            o[y:y + h] = np.roll(o[y:y + h], rnd.randrange(-120, 120), 1)
        f = o
    elif kind == "dip" and adt < 0.2:
        f = f * (adt / 0.2) ** 0.8
    elif kind == "fadein" and 0 <= dt < 0.5:
        f = f * ease_io(dt / 0.5)
    return f

# ------------------------------------------------------------------ main
def shot_at(t):
    for i, s in enumerate(SHOTS):
        if s[0] <= t < s[1]: return i
    return len(SHOTS) - 1

def render_frame(n):
    t = n / FPS
    i = shot_at(t)
    a, b, key, t0, cam, tr = SHOTS[i]
    lt = t - a
    if key.startswith("GFX:"):
        f = GFX[key[4:]](lt, b - a).astype(np.float32)
        f = grade(f, n, footage=False)
    else:
        fr = load_shot(i)
        idx = min(int(round(lt * FPS)), len(fr) - 1)
        img = camera(fr[idx], cam, lt / (b - a), t)
        f = grade(img.astype(np.float32), n)
    # transition into this shot (after cut) and into the next one (before cut)
    f = transition(f, tr, lt)
    if i + 1 < len(SHOTS):
        nxt = SHOTS[i + 1]
        f = transition(f, nxt[5], t - nxt[0])
    # final fade out
    if t > TOTAL - 0.8: f = f * max(0, (TOTAL - t) / 0.8)
    # text layer
    shake = 0
    day_counter(f, t)
    for ev in TEXTS:
        shake = max(shake, ev.draw(f, t) or 0)
    if shake > 0.5:
        Mx = np.float32([[1, 0, random.uniform(-shake, shake)], [0, 1, random.uniform(-shake, shake)]])
        f = cv2.warpAffine(f, Mx, (W, H), borderMode=cv2.BORDER_REFLECT)
    return np.clip(f, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    out = sys.argv[1]
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    ts, te = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0, TOTAL)
    ow, oh = int(W * scale) // 2 * 2, int(H * scale) // 2 * 2
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{oh}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow" if scale == 1 else "veryfast",
                            "-crf", "18" if scale == 1 else "24", "-maxrate", "12M", "-bufsize", "24M", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    n0, n1 = int(ts * FPS), int(te * FPS)
    for n in range(n0, n1):
        fr = render_frame(n)
        if scale != 1: fr = cv2.resize(fr, (ow, oh), interpolation=cv2.INTER_AREA)
        enc.stdin.write(fr.tobytes())
        if n % 150 == 0: print(f"frame {n}/{n1}", flush=True)
    enc.stdin.close(); enc.wait()
    print("done", out)
