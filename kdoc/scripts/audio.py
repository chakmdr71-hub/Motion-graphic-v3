"""Original score + synthesized SFX + clip ambience + voiceover (unaltered) mix."""
import sys, math, subprocess
import numpy as np
from scipy.signal import lfilter, fftconvolve, butter, sosfilt
sys.path.insert(0, "/home/user/Motion-graphic-v3/kdoc/scripts")
from shots import SHOTS, SRC, U
from timeline import TEXTS
from score import score

SR = 48000
TOTAL = 72.0
N = int(SR * TOTAL)
rng = np.random.default_rng(11)
OUT = "/home/user/Motion-graphic-v3/kdoc/sound/"

def tt(d): return np.arange(int(SR * d)) / SR
def mtof(m): return 440 * 2 ** ((m - 69) / 12)
def lp(x, fc, order=2):
    return sosfilt(butter(order, min(fc, SR / 2 - 100) / (SR / 2), "low", output="sos"), x)
def hp(x, fc, order=2):
    return sosfilt(butter(order, fc / (SR / 2), "high", output="sos"), x)
def bp(x, lo, hi):
    return sosfilt(butter(2, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos"), x)
def saw(f, t, ph=0): return 2 * ((f * t + ph) % 1) - 1
def env_adsr(n, a, r):
    e = np.ones(n); na, nr = int(a * SR), int(r * SR)
    if na: e[:na] = np.linspace(0, 1, na)
    if nr: e[-nr:] *= np.linspace(1, 0, nr)
    return e
def put(buf, x, t, g=1.0):
    i = int(t * SR)
    if i >= len(buf): return
    if i < 0: x = x[-i:]; i = 0
    n = min(len(x), len(buf) - i)
    if x.ndim == 1 and buf.ndim == 2: x = np.stack([x, x], 1)
    buf[i:i + n] += x[:n] * g
def db(x): return 10 ** (x / 20)

# ----------------------------------------------------------------- SFX
def whoosh(d=0.45, lo=300, hi=4000, rev=False):
    n = int(SR * d); x = rng.normal(0, 1, n)
    t = np.linspace(0, 1, n)
    out = np.zeros(n); seg = 256
    for k in range(0, n, seg):
        f = lo * (hi / lo) ** (math.sin(math.pi * t[k]) )
        out[k:k + seg] = x[k:k + seg]
    # time-varying via crossfaded band filters
    lows = lp(x, lo * 2); highs = bp(x, hi * 0.5, min(hi * 1.5, 20000))
    shape = np.sin(np.pi * t) ** 2
    y = lows * (1 - shape) + highs * shape * 0.6
    e = np.sin(np.pi * t) ** 1.5
    if rev: e = t ** 2.5 * (1 - (t > 0.97) * (t - 0.97) / 0.03)
    return y * e * 0.5

def boom(d=2.2, f0=110, f1=32, g=1.0):
    t = tt(d)
    f = f1 + (f0 - f1) * np.exp(-t * 9)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = np.sin(ph) * np.exp(-t * 2.0)
    n = lp(rng.normal(0, 1, len(t)), 900) * np.exp(-t * 6) * 0.6
    c = rng.normal(0, 1, len(t)) * np.exp(-t * 60) * 0.5
    return (s + n + c) * g * 0.9

def hit(d=1.2):
    t = tt(d)
    n = bp(rng.normal(0, 1, len(t)), 200, 6000) * np.exp(-t * 7)
    s = np.sin(2 * np.pi * 70 * t) * np.exp(-t * 5)
    return (n * 0.5 + s * 0.6)

def pop(f0=700, f1=1500):
    t = tt(0.12)
    f = f0 + (f1 - f0) * (1 - np.exp(-t * 60))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 38)
    c = hp(rng.normal(0, 1, len(t)), 3000) * np.exp(-t * 300) * 0.3
    return (s + c) * 0.55

def click(f=3500, g=1.0):
    t = tt(0.035)
    return bp(rng.normal(0, 1, len(t)), f * 0.6, f * 1.4) * np.exp(-t * 180) * 0.9 * g

def glitch(d=0.28):
    n = int(SR * d); y = np.zeros(n); k = 0
    while k < n:
        L = int(rng.uniform(0.012, 0.04) * SR)
        f = rng.choice([180, 330, 660, 990, 1400, 2400])
        L = min(L, n - k); t = np.arange(L) / SR
        y[k:k + L] = np.sign(np.sin(2 * np.pi * f * t)) * rng.uniform(0.2, 0.6)
        k += L
    y += np.round(rng.normal(0, 1, n) * 3) / 3 * 0.25
    return lp(y, 7000) * env_adsr(n, 0.005, 0.05) * 0.45

def shimmer(d=0.9):
    t = tt(d); y = np.zeros(len(t))
    for f in [1760, 2217, 2637, 3520]:
        y += np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * (0.5 + 0.5 * np.sin(2 * np.pi * 9 * t + f))
    return y * env_adsr(len(t), 0.25, 0.5) * 0.06

def riser(d=1.6):
    t = tt(d); p = t / d
    n = hp(rng.normal(0, 1, len(t)), 1500) * p ** 2 * 0.35
    f = 200 * (8 ** p)
    s = saw(1, np.cumsum(f) / SR) * 0.12 * p ** 2
    return lp(n + s, 9000)

def zap(d=0.6):
    t = tt(d)
    y = rng.normal(0, 1, len(t)) * (rng.random(len(t)) < 0.08)
    y = bp(np.convolve(y, np.ones(30) / 30, "same") * 20, 800, 9000)
    y += np.sin(2 * np.pi * 120 * t) * 0.3 * (np.sin(2 * np.pi * 7 * t) > 0)
    return y * np.exp(-t * 3) * 0.45

def tick(): return click(5000, 0.5)

# ----------------------------------------------------------------- MUSIC
def pad(notes, d, cutoff=1400, g=0.12, a=0.6, r=0.8):
    t = tt(d); y = np.zeros(len(t))
    for m in notes:
        f = mtof(m)
        for det in (-0.07, 0, 0.07):
            y += saw(f * 2 ** (det / 12), t, rng.random())
    y = lp(y, cutoff) / (len(notes) * 3)
    return y * env_adsr(len(t), a, r) * g

def pluck(m, d=0.35, g=0.08, cutoff=2600):
    t = tt(d)
    y = saw(mtof(m), t) * np.exp(-t * 9)
    return lp(y, cutoff) * g

def kick(g=0.7):
    t = tt(0.4)
    f = 45 + 90 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7) * g

def snare(g=0.25):
    t = tt(0.25)
    return (bp(rng.normal(0, 1, len(t)), 900, 6000) * np.exp(-t * 18) + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 25) * 0.5) * g

def hat(g=0.06):
    t = tt(0.06); return hp(rng.normal(0, 1, len(t)), 7000) * np.exp(-t * 70) * g

def sub(m, d, g=0.22):
    t = tt(d); return np.sin(2 * np.pi * mtof(m) * t) * env_adsr(len(t), 0.01, 0.08) * g

CH = {"Dm": [50, 53, 57], "Bb": [46, 50, 53], "Gm": [43, 46, 50], "A": [45, 49, 52], "F": [41, 45, 48],
      "C": [48, 52, 55], "D": [50, 54, 57]}

def music():
    mus = np.zeros(N); dry_perc = np.zeros(N)
    # A: mystery drone 0-10.56
    t = tt(10.8)
    drone = (saw(mtof(26), t) + saw(mtof(26) * 1.003, t, .3) + 0.6 * saw(mtof(33), t, .6))
    drone = lp(drone, 380) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.12 * t - 1.5)) * env_adsr(len(t), 1.5, 0.4) * 0.10
    put(mus, drone, 0)
    put(mus, pad([62, 65, 69], 10.6, 900, 0.07, 2.0, 0.4), 0)
    for k in range(10):  # heartbeat
        tb = 0.9 + k * 0.96
        if tb < 10.3: put(dry_perc, kick(0.45), tb); put(dry_perc, kick(0.28), tb + 0.22)
    for k in range(int(10 / 0.5)):
        put(dry_perc, tick(), 0.3 + k * 0.5, 0.5)
    put(mus, riser(1.4), 9.16, 0.9)
    # B: 10.56-13.14 suspense
    t = tt(2.7)
    trem = (saw(mtof(45), t) + saw(mtof(46), t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 12 * t))
    put(mus, lp(trem, 1200) * env_adsr(len(t), 0.3, 0.3) * 0.06, 10.56)
    put(mus, pad([38, 45, 50], 2.7, 700, 0.10, 0.2, 0.4), 10.56)
    put(mus, riser(1.0), 12.14, 0.8)
    # C/D: drive 13.14-48.32 (120 bpm), E: 48.32-63.56 lighter, F: uplift 63.56-72
    beat = 0.5
    prog1 = ["Dm", "Bb", "Gm", "A"]
    prog2 = ["F", "C", "Dm", "Bb"]
    t0 = 13.14
    k = 0
    while t0 + k * beat < 63.56:
        tb = t0 + k * beat
        bar = k // 4
        intense = 37.98 <= tb < 48.32
        light = tb >= 48.32
        ch = (prog2 if light else prog1)[(bar // 2) % 4]
        notes = CH[ch]
        if k % 8 == 0:
            put(mus, pad([n + 12 for n in notes], 4.1, 1600 if intense else 1100, 0.07 if not intense else 0.09, 0.3, 0.6), tb)
        # kick / snare
        if not light or k % 2 == 0: put(dry_perc, kick(0.55 if not light else 0.4), tb)
        if k % 4 in (1, 3) and not light: put(dry_perc, snare(0.18), tb)
        # sub bass 8ths
        for h in range(2):
            put(mus, sub(notes[0] - 12, 0.22, 0.16), tb + h * 0.25)
        # arp 8ths (16ths when intense)
        sub_n = 4 if intense else 2
        for h in range(sub_n):
            m = notes[(k * sub_n + h) % 3] + (24 if intense else 12) + (12 if (k + h) % 7 == 3 else 0)
            put(mus, pluck(m, 0.3, 0.06 if not light else 0.05), tb + h * beat / sub_n)
        if intense or (light and k % 1 == 0):
            for h in range(4 if intense else 2):
                put(dry_perc, hat(0.05 if intense else 0.035), tb + h * beat / (4 if intense else 2))
        k += 1
    # F: uplift resolve
    put(mus, riser(1.0), 62.56, 0.7)
    for i, (ch, d) in enumerate([("Bb", 1.5), ("F", 1.5), ("C", 2.64), ("D", 3.0)]):
        st = 63.56 + sum([1.5, 1.5, 2.64][:i])
        put(mus, pad([n + 12 for n in CH[ch]] + [CH[ch][0]], d + 1.2, 2200, 0.11, 0.3, 1.2), st)
        put(mus, sub(CH[ch][0] - 12, d, 0.18), st)
    for k2 in range(16):  # gentle arpeggio in finale
        tb = 63.56 + k2 * 0.375
        put(mus, pluck([74, 77, 81, 79][k2 % 4], 0.5, 0.045, 3500), tb)
    put(mus, boom(3.0, 90, 30, 0.6), 69.2)
    # reverb
    ir_t = tt(2.4)
    irL = rng.normal(0, 1, len(ir_t)) * np.exp(-ir_t * 2.6); irR = rng.normal(0, 1, len(ir_t)) * np.exp(-ir_t * 2.6)
    irL /= np.abs(irL).sum() ** 0.5 * 6; irR /= np.abs(irR).sum() ** 0.5 * 6
    wetL = fftconvolve(mus, irL)[:N]; wetR = fftconvolve(mus, irR)[:N]
    st = np.stack([mus + wetL * 0.5 + dry_perc, mus + wetR * 0.5 + dry_perc], 1)
    return st

# ----------------------------------------------------------------- SFX cues
def sfx_track():
    s = np.zeros((N, 2))
    for ev in TEXTS:
        st = ev.style
        if st == "pop": put(s, pop(), ev.t0, 0.8)
        elif st == "impact": put(s, boom(1.8, 120, 34, 0.9), ev.t0); put(s, hit(), ev.t0, 0.5)
        elif st == "type":
            n = ev.total;
            for c in range(n):
                put(s, click(rng.uniform(2500, 4200)), ev.t0 + c / 26, 0.35)
        elif st == "glitch": put(s, glitch(0.3), ev.t0, 0.9)
        elif st == "slide": put(s, whoosh(0.4, 400, 5000), ev.t0 - 0.1, 0.35)
        elif st == "fade": put(s, shimmer(1.0), ev.t0 - 0.1, 1.0)
        elif st == "rise": put(s, whoosh(0.5, 200, 2500), ev.t0 - 0.12, 0.3)
    for i, (a, b, key, t0, cam, tr) in enumerate(SHOTS):
        if tr == "whip": put(s, whoosh(0.42, 300, 6000), a - 0.22, 0.55)
        elif tr == "zoomblur": put(s, whoosh(0.55, 150, 3000, rev=True), a - 0.5, 0.6)
        elif tr == "flash": put(s, hit(), a, 0.55); put(s, whoosh(0.6, 300, 7000, rev=True), a - 0.58, 0.45)
        elif tr == "glitch": put(s, glitch(0.22), a - 0.08, 0.7)
        elif tr == "dip": put(s, boom(1.5, 80, 30, 0.45), a)
    # day counter ticks (accelerating with the count)
    tcur = 0.4
    while tcur < 2.5:
        put(s, click(6000, 0.4), tcur, 0.5); tcur += 0.09 - 0.05 * min(1, (tcur - 0.4) / 1.0) + 0.04 * max(0, (tcur - 1.6))
    # map pins
    for tp in (8.92, 8.98, 9.35): put(s, pop(500, 1100), tp, 0.7)
    # network: data blips
    for k in range(18): put(s, pop(1200 + 80 * (k % 5), 1800), 15.9 + k * 0.17, 0.18)
    put(s, pop(400, 900), 18.06, 0.7)  # STP pin
    # big drops
    put(s, boom(2.6, 100, 28, 1.0), 10.56)
    # UV + biogas electricity
    put(s, zap(1.2), 44.72, 0.8); put(s, zap(0.8), 46.0, 0.4); put(s, zap(0.9), 59.98, 0.55); put(s, zap(0.7), 61.15, 0.6)
    # recap nodes
    for i in range(6): put(s, pop(600 + i * 120, 1300 + i * 150), 66.6 + i * 0.34, 0.6)
    return s

# ----------------------------------------------------------------- clip ambience
def clip_amb():
    a = np.zeros((N, 2))
    for i, (st, en, key, t0, cam, tr) in enumerate(SHOTS):
        if key.startswith("GFX"): continue
        d = en - st + 0.1
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", U + SRC[key], "-t", f"{d:.3f}", "-vn",
                              "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout
        x = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
        if len(x) < 100: continue
        rms = np.sqrt((x ** 2).mean()) + 1e-9
        target = db(-24) if key == "toilet" else db(-33)
        x = x / rms * target
        x *= env_adsr(len(x), 0.04, 0.08)[:, None]
        put(a, x, st)
    return a

def load_vo():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "/home/user/Motion-graphic-v3/kdoc/audio/vo.m4a", "-ac", "2", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    out = np.zeros((N, 2)); out[:min(N, len(v))] = v[:N]
    return out

if __name__ == "__main__":
    vo = load_vo()
    vo_rms = np.sqrt((vo[np.abs(vo).max(1) > 1e-4] ** 2).mean())
    print("VO rms dBFS", 20 * np.log10(vo_rms))
    vo = vo * db(2.0)  # voiceover +2 dB (level only)
    m = score(N); s = sfx_track(); a = clip_amb()
    # sidechain ducking from VO envelope
    e = np.abs(vo).max(1)
    e = lfilter([1 - math.exp(-1 / (0.15 * SR))], [1, -math.exp(-1 / (0.15 * SR))], e)
    e = np.clip(e / (np.percentile(e[e > 1e-4], 90) + 1e-9), 0, 1)
    duck = 1 - 0.40 * e
    import tempfile, re
    def lufs(x):
        p = tempfile.mktemp(suffix=".wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f64le", "-ar", str(SR), "-ac", "2", "-i", "-", p],
                       input=np.ascontiguousarray(x, np.float64).tobytes(), check=True)
        o = subprocess.run(["ffmpeg", "-hide_banner", "-i", p, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
        return float(re.findall(r"I:\s+(-?[0-9.]+) LUFS", o)[-1])
    L_vo = lufs(vo)
    def norm(x, rel):
        return x * db(L_vo + rel - lufs(x))
    m = norm(m, -7.0) * duck[:, None]   # score 9 LU under VO, ducked further under speech
    s = norm(s, -12.0)
    a = norm(a, -17.0) * (1 - 0.35 * e)[:, None]
    print("VO LUFS", L_vo)
    mix = vo + m + s + a
    # gentle limiter
    pk = np.abs(mix).max()
    mix = mix * (0.89 / pk)  # linear gain only: voiceover dynamics untouched
    for name, x in [("music", m), ("sfx", s), ("ambience", a), ("mix", mix)]:
        x = np.clip(x / max(1, np.abs(x).max()), -1, 1)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f64le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        OUT + name + ".wav"], input=x.astype(np.float64).tobytes(), check=True)
    print("audio done")
