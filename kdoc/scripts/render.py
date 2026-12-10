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

# ------------------------------------------------------------------ footage
_cache = {}
def load_shot(i):
    if i in _cache: return _cache[i]
    for k in list(_cache):
        if k < i - 1: del _cache[k]
    a, b, key, t0, cam, tr = SHOTS[i]
    d = b - a + 0.2
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", U + SRC[key], "-t", f"{d:.3f}",
           "-vf", f"fps={FPS},scale={W}:{H}:flags=lanczos,unsharp=5:5:0.55:5:5:0.0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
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
