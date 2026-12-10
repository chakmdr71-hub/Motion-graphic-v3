"""Original dramatic cinematic score (synthesized), synced to the edit.
Mid-range-rich instruments so it reads on phone speakers:
strings ensemble, spiccato ostinato, brass 'braams', taiko, piano motif,
crashes, risers. Key: D minor -> D major finale. 120 bpm grid from 13.14 s."""
import math
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

SR = 48000
rng = np.random.default_rng(23)

def tt(d): return np.arange(int(SR * d)) / SR
def mtof(m): return 440 * 2 ** ((m - 69) / 12)
def _f(x, fc, kind, order=2):
    if isinstance(fc, (list, tuple)):
        w = [min(c, SR / 2 - 200) / (SR / 2) for c in fc]
    else:
        w = min(fc, SR / 2 - 200) / (SR / 2)
    return sosfilt(butter(order, w, kind, output="sos"), x)
def lp(x, fc): return _f(x, fc, "low")
def hp(x, fc): return _f(x, fc, "high")
def bp(x, lo, hi): return _f(x, [lo, hi], "band")
def saw(f, t, ph=0.0): return 2 * ((f * t + ph) % 1) - 1
def env(n, a, r, curve=1.0):
    e = np.ones(n); na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    if na: e[:na] = np.linspace(0, 1, na) ** curve
    if nr: e[-nr:] *= np.linspace(1, 0, nr) ** curve
    return e

def put(buf, x, t, g=1.0, pan=0.0):
    """buf: (N,2). x mono or stereo. pan -1..1"""
    i = int(t * SR)
    if i >= len(buf) or len(x) == 0: return
    if i < 0: x = x[-i:]; i = 0
    n = min(len(x), len(buf) - i)
    if x.ndim == 1:
        lg, rg = math.cos((pan + 1) * math.pi / 4), math.sin((pan + 1) * math.pi / 4)
        buf[i:i + n, 0] += x[:n] * g * lg * 1.414
        buf[i:i + n, 1] += x[:n] * g * rg * 1.414
    else:
        buf[i:i + n] += x[:n] * g

# ------------------------------------------------------------ instruments
def strings(notes, d, g=0.1, cutoff=3800, a=0.8, r=1.0, trem=0.0):
    t = tt(d); L = np.zeros(len(t)); R = np.zeros(len(t))
    vib = 1 + 0.0035 * np.sin(2 * np.pi * 5.3 * t + rng.random() * 6)
    for m in notes:
        f = mtof(m)
        for k, det in enumerate((-0.11, -0.05, 0.0, 0.05, 0.11)):
            ph = np.cumsum(f * 2 ** (det / 12) * vib) / SR + rng.random()
            v = 2 * (ph % 1) - 1
            if k % 2: L += v
            else: R += v
    y = np.stack([lp(L, cutoff), lp(R, cutoff)], 1) / (len(notes) * 2.5)
    y = hp(y.T, 90).T
    e = env(len(t), a, r)
    if trem: e = e * (1 - trem + trem * (0.5 + 0.5 * np.sin(2 * np.pi * 11 * t)))
    return y * e[:, None] * g

def spicc(m, g=0.1, d=0.16, bright=3200):
    t = tt(d)
    y = saw(mtof(m), t) + saw(mtof(m) * 1.004, t, 0.3) + 0.5 * saw(mtof(m + 12), t, 0.6)
    y = bp(y, 180, bright)
    return y * np.exp(-t * 22) * env(len(t), 0.004, 0.03) * g

def braam(notes, d=2.5, g=0.25):
    t = tt(d); y = np.zeros(len(t))
    for m in notes:
        f = mtof(m)
        y += saw(f, t) + saw(f * 1.006, t, .4) + 0.6 * np.sign(np.sin(2 * np.pi * f * 0.997 * t))
    y /= len(notes) * 2
    # opening filter: crossfade dark -> bright -> settle
    p = t / d
    sweep = np.sin(np.minimum(1, p * 3) * np.pi / 2) * (1 - 0.6 * p)
    out = lp(y, 280) * (1 - sweep) + lp(y, 2600) * sweep
    out = np.tanh(out * 2.2) * 0.6
    return out * env(len(t), 0.03, d * 0.7) * np.exp(-t * 0.6) * g

def taiko(g=0.5, tone=1.0):
    t = tt(0.7)
    f = 70 * tone + 90 * tone * np.exp(-t * 18)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 6)
    skin = bp(rng.normal(0, 1, len(t)), 120, 900) * np.exp(-t * 14) * 0.9
    hitn = bp(rng.normal(0, 1, len(t)), 1500, 6000) * np.exp(-t * 90) * 0.4
    return np.tanh((body + skin + hitn) * 1.5) * g

def clap(g=0.2):
    t = tt(0.3); n = rng.normal(0, 1, len(t))
    e = np.exp(-t * 20) + 0.6 * np.exp(-((t - 0.012) * 400) ** 2) + 0.5 * np.exp(-((t - 0.024) * 400) ** 2)
    return bp(n, 800, 5000) * e * g

def hat(g=0.06):
    t = tt(0.07); return hp(rng.normal(0, 1, len(t)), 6500) * np.exp(-t * 60) * g

def crash(g=0.25, d=2.5):
    t = tt(d); n = hp(rng.normal(0, 1, len(t)), 4000)
    return n * np.exp(-t * 1.8) * env(len(t), 0.002, 0.3) * g

def rev_cymbal(d=1.2, g=0.25):
    return crash(g, d)[::-1]

def riser(d=1.6, g=0.3):
    t = tt(d); p = t / d
    n = hp(rng.normal(0, 1, len(t)), 1200) * p ** 2.2
    f = 180 * (10 ** p)
    s = (2 * ((np.cumsum(f) / SR) % 1) - 1) * 0.25 * p ** 2
    return lp(n * 0.4 + s, 10000) * g

def piano(m, d=2.2, g=0.18):
    t = tt(d); f = mtof(m); y = np.zeros(len(t))
    for k, (amp, dec) in enumerate([(1, 2.2), (0.5, 3.0), (0.28, 4.0), (0.15, 5.5), (0.08, 7)]):
        y += amp * np.sin(2 * np.pi * f * (k + 1) * (1 + 0.0004 * k * k) * t) * np.exp(-t * dec)
    y += bp(rng.normal(0, 1, len(t)), 2000, 7000) * np.exp(-t * 80) * 0.05
    return y * env(len(t), 0.002, 0.3) * g

def sub(m, d, g=0.08):
    t = tt(d); return np.sin(2 * np.pi * mtof(m) * t) * env(len(t), 0.01, 0.06) * g

CH = {"Dm": [50, 53, 57], "Bb": [46, 50, 53], "Gm": [43, 46, 50], "A": [45, 49, 52],
      "F": [41, 45, 48], "C": [48, 52, 55], "D": [50, 54, 57], "Bbmaj": [46, 50, 53]}

def hit_big(buf, perc, t, notes=(26, 33, 38), g=1.0):
    put(buf, braam([n for n in notes], 3.0, 0.30 * g), t)
    put(perc, taiko(0.7 * g, 0.9), t)
    put(perc, crash(0.22 * g, 3.0), t, pan=0.2)

def score(N):
    mus = np.zeros((N, 2)); perc = np.zeros((N, 2))
    # ---- I. Mystery 0 - 10.56
    put(mus, strings([50, 57], 10.8, 0.09, 2200, 2.5, 0.4), 0)                      # D3/A3 bed
    for i, (m, tm) in enumerate([(74, 0.15), (69, 0.9), (77, 1.65), (76, 2.4),       # piano motif
                                 (74, 3.6), (69, 4.35), (72, 5.1), (70, 5.85),
                                 (74, 7.36), (69, 7.86), (77, 8.36), (76, 8.86)]):
        put(mus, piano(m, 2.4, 0.16), tm, pan=(-0.3 if i % 2 else 0.3))
    for k in range(int(10 / 0.5)):                                                   # tick-tock
        put(perc, hat(0.05 if k % 2 else 0.035), 0.25 + k * 0.5, pan=0.4 if k % 2 else -0.4)
    for k in range(8):                                                               # heartbeat taiko
        tb = 2.42 + k * 0.96
        if tb < 10.2: put(perc, taiko(0.30, 0.8), tb); put(perc, taiko(0.18, 0.8), tb + 0.2)
    put(mus, strings([62, 63], 5.0, 0.07, 3500, 2.0, 0.2, trem=0.6), 2.42)         # tension cluster
    for k in range(int((10.56 - 7.36) / 0.25)):                                     # ostinato crescendo
        put(mus, spicc(62 if k % 4 else 50, 0.05 + 0.06 * k / 12), 7.36 + k * 0.25)
    put(mus, riser(1.6, 0.35), 8.96); put(perc, rev_cymbal(1.3, 0.3), 9.26)
    # ---- II. Reveal 10.56 - 13.14
    hit_big(mus, perc, 10.56)
    put(mus, strings([62, 69, 74], 2.7, 0.10, 4200, 0.1, 0.5, trem=0.7), 10.56)
    for k in range(8):  # taiko roll into the drive
        put(perc, taiko(0.15 + 0.05 * k, 1.1), 12.14 + k * 0.125)
    put(mus, riser(1.0, 0.3), 12.14); put(perc, rev_cymbal(0.9, 0.25), 12.24)
    # ---- III. Journey drive 13.14 - 63.56  (beat 0.5 s)
    beat = 0.5
    prog1 = ["Dm", "Bb", "Gm", "A"]
    prog2 = ["F", "C", "Dm", "Bb"]
    k = 0
    while 13.14 + k * beat < 63.56 - 1e-6:
        tb = 13.14 + k * beat
        intense = 37.98 <= tb < 48.32
        light = tb >= 48.32
        bar = k // 4
        ch = (prog2 if light else prog1)[(bar // 2) % 4]
        nts = CH[ch]
        if k % 8 == 0:   # chord change every 2 bars
            hi = [n + 12 for n in nts] + ([n + 24 for n in nts[:2]] if intense else [])
            put(mus, strings(hi, 4.2, 0.10 if not intense else 0.12, 4200 if intense else 3600, 0.25, 0.6), tb)
            put(mus, braam([nts[0] - 12, nts[0] - 5], 3.0, 0.10 if not light else 0.06), tb)
            put(mus, sub(nts[0] - 12, 3.9, 0.06), tb)
        # spiccato ostinato
        div = 4 if intense else 2
        for h in range(div):
            m = nts[[0, 2, 1, 2][(k * div + h) % 4]] + (24 if intense else 12)
            acc = 1.25 if h == 0 else 1.0
            put(mus, spicc(m, 0.075 * acc), tb + h * beat / div, pan=(-0.25 if h % 2 else 0.25))
        # taiko groove
        pos = k % 4
        if not light:
            if pos == 0: put(perc, taiko(0.42), tb)
            if pos == 2: put(perc, taiko(0.30, 1.15), tb); put(perc, taiko(0.22, 1.15), tb + 0.25)
            if pos in (1, 3): put(perc, clap(0.16), tb)
            if intense: put(perc, taiko(0.2, 1.3), tb + 0.375)
        else:
            if pos == 0: put(perc, taiko(0.32), tb)
            if pos == 2: put(perc, clap(0.10), tb)
        nh = 4 if intense else 2
        for h in range(nh):
            put(perc, hat(0.05 if intense else 0.035), tb + h * beat / nh, pan=0.5)
        k += 1
    # story accents
    for ta in (18.45, 26.76, 38.56, 44.70):
        hit_big(mus, perc, ta, g=0.55)
    for ta in (59.96, 61.15):
        put(perc, taiko(0.45), ta); put(perc, crash(0.12, 1.5), ta)
    put(mus, riser(1.2, 0.3), 37.0); put(perc, rev_cymbal(1.0, 0.22), 37.0)
    put(mus, riser(1.0, 0.3), 62.56); put(perc, rev_cymbal(1.0, 0.28), 62.56)
    # ---- IV. Finale 63.56 - 72 : uplifting, epic
    seq = [("Bbmaj", 63.56, 1.5), ("F", 65.06, 1.44), ("C", 66.50, 2.70), ("D", 69.20, 2.8)]
    for ch, st, d in seq:
        nts = CH[ch]
        put(mus, strings([n + 12 for n in nts] + [nts[0] + 24, nts[2] + 24], d + 1.0, 0.14, 5000, 0.2, 1.0), st)
        put(mus, braam([nts[0] - 12, nts[0] - 5, nts[0]], d + 0.5, 0.12), st)
        put(mus, sub(nts[0] - 12, d, 0.07), st)
    for k2 in range(int((69.2 - 63.56) / 0.25)):
        tb = 63.56 + k2 * 0.25
        put(mus, spicc([74, 77, 81, 79, 77, 74, 72, 74][k2 % 8], 0.07), tb, pan=0.2)
        if k2 % 2 == 0: put(perc, taiko(0.36 if k2 % 4 == 0 else 0.22, 1.0), tb)
        put(perc, hat(0.04), tb, pan=0.5)
    put(mus, riser(1.4, 0.32), 67.8); put(perc, rev_cymbal(1.2, 0.3), 68.0)
    hit_big(mus, perc, 69.2, notes=(26, 38, 42, 45), g=1.1)
    for i, m in enumerate([74, 78, 81, 86]):
        put(mus, piano(m, 2.6, 0.13), 69.4 + i * 0.3)
    # ---- reverb (hall) on music bus
    ir_t = tt(2.8)
    irs = []
    for _ in range(2):
        ir = rng.normal(0, 1, len(ir_t)) * np.exp(-ir_t * 2.2)
        ir = lp(ir, 6000); ir /= np.sqrt((ir ** 2).sum()) * 2.2
        irs.append(ir)
    wet = np.stack([fftconvolve(mus[:, 0], irs[0])[:N], fftconvolve(mus[:, 1], irs[1])[:N]], 1)
    pwet = np.stack([fftconvolve(perc[:, 0], irs[0])[:N], fftconvolve(perc[:, 1], irs[1])[:N]], 1)
    out = mus + wet * 0.55 + perc + pwet * 0.25
    # tame lows (~-7 dB below 150 Hz) so energy sits where phone speakers play
    low = lp(out.T, 150).T
    out = out - 0.55 * low
    out = hp(out.T, 45).T
    # fade tail
    nf = int(0.8 * SR); out[-nf:] *= np.linspace(1, 0, nf)[:, None]
    return out
