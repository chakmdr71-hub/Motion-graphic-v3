"""Original score + sound design for the Howrah Bridge short, ducked under the untouched VO.

Everything here is synthesised from scratch (no samples, no audio from the reference clips).
"""
import os
import subprocess
import sys
import wave

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edl import CAPS, DUR, IMPACTS, ROOT, SHOTS, TYPE_CPS, VO, WORK, caption_chars

SR = 48000
N = int((DUR + 3) * SR)
rng = np.random.default_rng(21)


def tt(d):
    return np.arange(int(d * SR)) / SR


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def sos(kind, f, order=2):
    return signal.butter(order, f, kind, fs=SR, output="sos")


def filt(x, kind, f, order=2):
    return signal.sosfilt(sos(kind, f, order), x, axis=0)


def sumpad(*xs):
    L = max(len(x) for x in xs)
    return sum(np.pad(x, (0, L - len(x))) for x in xs)


def norm(x, p=1.0):
    m = np.abs(x).max()
    return x / m * p if m > 0 else x


def ir(decay=2.2, pre=0.012, bright=5000, seed=0):
    r = np.random.default_rng(seed)
    t = tt(decay * 1.3)
    out = np.zeros((len(t), 2))
    for c in range(2):
        n = r.normal(0, 1, len(t)) * np.exp(-t * 6.9 / decay)
        n = filt(n, "low", bright)
        n[: int(pre * SR)] = 0
        for k in range(6):  # early reflections
            i = int((pre + r.uniform(0.003, 0.04)) * SR)
            n[i] += r.uniform(0.3, 0.7) * (-1) ** k
        out[:, c] = n
    return out / np.sqrt((out ** 2).sum(0).mean())


IR_HALL = ir(2.8, 0.02, 4500, 1)
IR_ROOM = ir(0.45, 0.004, 7000, 2)
IR_PLATE = ir(1.6, 0.008, 9000, 3)


def verb(x, irr, wet):
    if x.ndim == 1:
        x = np.stack([x, x], 1)
    w = np.stack([signal.fftconvolve(x[:, c], irr[:, c])[: len(x)] for c in range(2)], 1)
    return x * (1 - wet) + w * wet * 0.35


def stereo(x, pan=0.0):
    l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    return np.stack([x * l, x * r], 1) * 1.414


music = np.zeros((N, 2))
sfx = np.zeros((N, 2))


def place(bus, x, t0, gain=1.0):
    if x.ndim == 1:
        x = stereo(x)
    i = int(round(t0 * SR))
    if i < 0:
        x, i = x[-i:], 0
    L = min(len(x), N - i)
    if L > 0:
        bus[i:i + L] += x[:L] * gain


# ============================== instruments ==============================
def saw(f, d, det=(0.0,), nh=24):
    t = tt(d)
    out = np.zeros(len(t))
    for dt in det:
        ff = f * (1 + dt)
        for h in range(1, nh + 1):
            if ff * h > SR / 2.2:
                break
            out += np.sin(2 * np.pi * ff * h * t + h * 1.3 + dt * 99) / h
    return out / len(det)


def adsr(n, a, r, sus=1.0):
    e = np.ones(n) * sus
    ai, ri = int(a * SR), int(r * SR)
    e[:ai] = np.linspace(0, sus, ai)
    if ri:
        e[-ri:] *= np.linspace(1, 0, ri) ** 1.5
    return e


def pad(notes, d, cutoff=1400, a=1.2, r=1.4, pan_spread=0.6):
    out = np.zeros((int(d * SR), 2))
    for k, m in enumerate(notes):
        for c, det in enumerate(((-0.004, 0.003), (0.004, -0.002))):
            s = saw(mtof(m), d, det, nh=16)
            out[:, c] += s
    out = filt(out, "low", cutoff)
    return out * adsr(len(out), a, r)[:, None] / len(notes)


def piano(m, d=3.5, vel=1.0):
    f = mtof(m)
    t = tt(d)
    B = 0.0004
    s = np.zeros(len(t))
    for n in range(1, 12):
        fn = n * f * np.sqrt(1 + B * n * n)
        if fn > SR / 2.3:
            break
        s += (1 / n ** 1.1) * np.sin(2 * np.pi * fn * t + n) * np.exp(-t * (0.7 + 0.45 * n) * (1 + f / 900))
    ham = filt(rng.normal(0, 1, len(t)) * np.exp(-t * 180), "band", (300, 3000)) * 0.15
    s = (s + ham) * np.clip(t / 0.003, 0, 1)
    return s * vel


def pluck(m, d=0.6, bright=3000):
    t = tt(d)
    s = saw(mtof(m), d, (0.0, 0.006), nh=20) * np.exp(-t * 7)
    env_f = filt(s, "low", bright)
    return env_f * np.clip(t / 0.002, 0, 1)


def bass8(m, d=0.28, cutoff=600):
    t = tt(d)
    s = saw(mtof(m), d, (0.0, 0.003), nh=30)
    s = filt(s, "low", cutoff, 3) * np.exp(-t * 5) * np.clip(t / 0.004, 0, 1)
    return s + 0.5 * np.sin(2 * np.pi * mtof(m) * t) * np.exp(-t * 4)


def braam(root=38, d=3.2):
    t = tt(d)
    s = np.zeros(len(t))
    for m, a in ((root, 1.0), (root + 7, 0.7), (root + 12, 0.6), (root + 19, 0.3)):
        s += a * saw(mtof(m), d, (-0.006, 0.0, 0.007), nh=40)
    # filter sweep open/close via 3 bands crossfaded
    lo = filt(s, "low", 300, 2)
    hi = filt(s, "low", 2200, 2)
    env = np.clip(t / 0.08, 0, 1) * np.exp(-t * 0.9)
    open_ = np.exp(-t * 2.2)
    s = lo * (1 - open_) + hi * open_
    s = np.tanh(s * 1.8) * env
    sub = np.sin(2 * np.pi * (mtof(root - 12) * (1 + 0.6 * np.exp(-t * 6))) * t) * np.exp(-t * 1.2)
    return norm(s, 0.8) + sub * 0.7


def hit(d=2.5, f0=62):
    t = tt(d)
    body = np.sin(2 * np.pi * np.cumsum(f0 * (1 + 2.5 * np.exp(-t * 30))) / SR) * np.exp(-t * 3.0)
    slap = filt(rng.normal(0, 1, len(t)) * np.exp(-t * 40), "band", (120, 2500))
    return norm(body + 0.35 * slap)


def taiko(d=1.2):
    t = tt(d)
    body = np.sin(2 * np.pi * np.cumsum(95 * (1 + 0.8 * np.exp(-t * 25))) / SR) * np.exp(-t * 6)
    skin = filt(rng.normal(0, 1, len(t)) * np.exp(-t * 60), "band", (200, 1200))
    return norm(body + 0.5 * skin)


def noise_sweep(d, f0, f1, q=0.35, rev=False):
    """band-passed noise whose centre moves from f0 to f1 (STFT domain)"""
    n = rng.normal(0, 1, int(d * SR))
    f, tt_, Z = signal.stft(n, SR, nperseg=1024)
    prog = np.linspace(0, 1, Z.shape[1])
    if rev:
        prog = prog[::-1]
    fc = f0 * (f1 / f0) ** prog
    bw = fc * q
    G = np.exp(-((f[:, None] - fc[None, :]) / bw[None, :]) ** 2)
    _, y = signal.istft(Z * G, SR, nperseg=1024)
    return norm(y[: len(n)])


def whoosh(d=0.55, f0=250, f1=3500, pan_from=-0.8, pan_to=0.8):
    s = noise_sweep(d, f0, f1, 0.5)
    t = np.linspace(0, 1, len(s))
    env = np.sin(np.pi * t ** 0.7) ** 2
    s = s * env
    pan = pan_from + (pan_to - pan_from) * t
    return np.stack([s * np.cos((pan + 1) * np.pi / 4), s * np.sin((pan + 1) * np.pi / 4)], 1) * 1.414


def riser(d=2.0):
    t = tt(d)
    x = t / d
    s = noise_sweep(d, 300, 7000, 0.6) * x ** 2
    ph = 2 * np.pi * np.cumsum(110 * 2 ** (3 * x)) / SR
    s += 0.5 * (np.sin(ph) + 0.5 * np.sin(1.5 * ph)) * x ** 2.5
    return norm(s)


def key_click(v=1.0):
    t = tt(0.12)
    tr = filt(rng.normal(0, 1, len(t)), "high", 4000) * np.exp(-t * 1500)
    body = filt(rng.normal(0, 1, len(t)), "band", (rng.uniform(1500, 2200), rng.uniform(3500, 4800))) * np.exp(-t * 300)
    th = np.sin(2 * np.pi * rng.uniform(170, 260) * t) * np.exp(-t * 90)
    s = 0.7 * tr + 0.8 * body + 0.6 * th
    rel = int(rng.uniform(0.055, 0.085) * SR)
    s[rel:] += 0.35 * (filt(rng.normal(0, 1, len(t) - rel), "band", (2000, 5000)) * np.exp(-t[: len(t) - rel] * 900))
    return norm(s, v)


def paper_slide(d=0.45):
    t = tt(d)
    s = filt(rng.normal(0, 1, len(t)), "band", (900, 6500))
    crack = np.zeros(len(t))
    idx = rng.integers(0, len(t), int(d * 220))
    crack[idx] = rng.normal(0, 1, len(idx))
    crack = filt(crack, "band", (1500, 8000)) * 3
    env = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.2
    return norm((s * 0.5 + crack) * env)


def paper_pop():
    t = tt(0.25)
    th = np.sin(2 * np.pi * 140 * t) * np.exp(-t * 35)
    cr = filt(rng.normal(0, 1, len(t)), "band", (1200, 7000)) * np.exp(-t * 45)
    return norm(th + 0.6 * cr)


def glitch(d=0.3):
    t = tt(d)
    hold = np.repeat(rng.normal(0, 1, int(d * 900) + 1), SR // 900 + 1)[: len(t)]
    sq = np.sign(np.sin(2 * np.pi * rng.uniform(300, 900) * t)) * (rng.random(len(t)) > 0.5)
    gate = np.repeat(rng.random(int(d * 40) + 1) > 0.35, SR // 40 + 1)[: len(t)]
    s = (0.6 * hold + 0.4 * sq) * gate
    s = np.round(s * 6) / 6
    return norm(filt(s, "band", (200, 7000)) * np.exp(-t * 4))


def drip():
    t = tt(0.25)
    f = 700 * (1 + 1.6 * (1 - np.exp(-t * 60)))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 28) * np.clip(t / 0.001, 0, 1)
    return norm(s)


def bubble():
    t = tt(0.08)
    f = rng.uniform(500, 1400) * (1 + 2 * t / 0.08)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 50)


def sparkle():
    t = tt(0.4)
    f = rng.uniform(2200, 5200)
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * f * 2.01 * t)) * np.exp(-t * 14)


def tick(f=3000):
    t = tt(0.04)
    return norm(filt(rng.normal(0, 1, len(t)), "band", (f * 0.7, f * 1.4)) * np.exp(-t * 350) + 0.4 * np.sin(2 * np.pi * f * t) * np.exp(-t * 300))


def heartbeat():
    t = tt(0.7)
    s = np.zeros(len(t))
    for off, a in ((0.0, 1.0), (0.2, 0.7)):
        i = int(off * SR)
        tl = t[: len(t) - i]
        s[i:] += a * np.sin(2 * np.pi * (50 + 25 * np.exp(-tl * 30)) * tl) * np.exp(-tl * 16)
    return norm(filt(s, "low", 160))


def chime(m=88):
    t = tt(2.0)
    f = mtof(m)
    s = sum(a * np.sin(2 * np.pi * f * k * t) * np.exp(-t * (1.5 + k)) for k, a in ((1, 1), (2.76, 0.4), (5.4, 0.2)))
    return norm(s)


def mri_knock(d):
    t = tt(d)
    gate = ((t * 8) % 1 < 0.35).astype(float) * (((t * 2) % 1) < 0.8)
    s = np.sign(np.sin(2 * np.pi * 1180 * t)) * 0.3 + np.sin(2 * np.pi * 60 * t) * 0.5
    s = filt(s * gate, "band", (60, 3000)) * np.clip(t / 0.2, 0, 1) * np.clip((d - t) / 0.2, 0, 1)
    return norm(s)


def hum(d, f=110):
    t = tt(d)
    s = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.02 * t) + 0.2 * np.sin(2 * np.pi * f * 3 * t)
    s *= 0.7 + 0.3 * np.sin(2 * np.pi * 4 * t)
    return norm(s) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.3, 0, 1)


def sand(d):
    t = tt(d)
    s = filt(rng.normal(0, 1, len(t)) * (rng.random(len(t)) > 0.6), "band", (2500, 9000))
    return norm(s) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.3, 0, 1)


def ash(d):
    t = tt(d)
    g = np.zeros(len(t))
    k = rng.integers(0, len(t), int(d * 900))
    g[k] = rng.normal(0, 1, len(k)) * (t[k] / d)
    g = filt(g, "band", (1200, 9000))
    return norm(g + 0.4 * noise_sweep(d, 400, 5000, 0.6) * (t / d))


# ============================== new SFX for this film ==============================
def env_fade(x, a=0.05, r=0.1):
    n = len(x)
    e = np.ones(n)
    ai, ri = max(1, int(a * SR)), max(1, int(r * SR))
    e[:ai] = np.linspace(0, 1, ai)
    e[-ri:] *= np.linspace(1, 0, ri)
    return x * e if x.ndim == 1 else x * e[:, None]


def clank(f0=420, d=1.6, bright=1.0):
    """struck steel: inharmonic partials + transient"""
    t = tt(d)
    s = np.zeros(len(t))
    for k, (ratio, amp, dec) in enumerate(((1.0, 1.0, 3.0), (2.76, 0.7, 4.5), (5.40, 0.5, 6.0), (8.93, 0.35, 9.0), (13.3, 0.2, 12.0))):
        s += amp * np.sin(2 * np.pi * f0 * ratio * t + k) * np.exp(-t * dec)
    tr = filt(rng.normal(0, 1, len(t)) * np.exp(-t * 90), "high", 1500) * bright
    return norm(s * np.clip(t / 0.0015, 0, 1) + 0.8 * tr)


def anvil():
    return norm(sumpad(clank(510, 2.2, 1.2), 0.6 * clank(1270, 1.4, 0.6), 0.8 * hit(0.6, 110)))


def sizzle(d=1.6):
    t = tt(d)
    n = filt(rng.normal(0, 1, len(t)), "band", (2500, 11000))
    flick = 0.55 + 0.45 * np.abs(filt(rng.normal(0, 1, len(t)), "low", 25)) * 3
    pops = np.zeros(len(t))
    idx = rng.integers(0, len(t), int(d * 60))
    pops[idx] = rng.normal(0, 1.5, len(idx))
    pops = filt(pops, "band", (1500, 7000))
    return norm((n * np.clip(flick, 0, 1.5) + pops) * np.clip(t / 0.05, 0, 1) * np.exp(-t * 0.6))


def crackle(d=1.5, dens=500):
    t = tt(d)
    g = np.zeros(len(t))
    k = rng.integers(0, len(t), int(d * dens))
    g[k] = rng.normal(0, 1, len(k))
    return norm(filt(g, "band", (2000, 10000))) * np.exp(-t * 1.2)


def pneumatic(d=2.0, rate=18):
    t = tt(d)
    out = np.zeros(len(t))
    x = 0.0
    while x < d - 0.1:
        burst = rng.uniform(0.35, 0.7)
        y = x
        while y < min(d - 0.05, x + burst):
            c = clank(rng.uniform(900, 1300), 0.12, 1.5)
            i = int(y * SR)
            L = min(len(c), len(out) - i)
            out[i:i + L] += c[:L] * rng.uniform(0.6, 1.0)
            y += 1 / rate
        x = y + rng.uniform(0.15, 0.3)
    air = filt(rng.normal(0, 1, len(t)), "band", (800, 5000)) * 0.15
    return norm(out + air)


def river(d):
    t = tt(d)
    b = np.cumsum(rng.normal(0, 1, len(t)))
    b = filt(b - np.convolve(b, np.ones(4800) / 4800, "same"), "band", (60, 900))
    lap = filt(rng.normal(0, 1, len(t)), "band", (300, 2500)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.45 * t) ** 2)
    return env_fade(norm(norm(b) + 0.35 * norm(lap)), 0.4, 0.5)


def crowd(d):
    t = tt(d)
    s = np.zeros(len(t))
    for k in range(10):
        f = rng.uniform(250, 900)
        voice = filt(rng.normal(0, 1, len(t)), "band", (f, f * 2.2))
        am = np.clip(filt(rng.normal(0, 1, len(t)), "low", rng.uniform(2, 5)) * 8, 0, None)
        s += voice * am
    return env_fade(norm(s), 0.3, 0.4)


def horn(d=0.35, f=420):
    t = tt(d)
    s = np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + np.sin(2 * np.pi * f * 1.26 * t)
    return env_fade(norm(filt(s, "band", (300, 2500))), 0.01, 0.05)


def engine(d):
    t = tt(d)
    s = saw(48, d, (0.0, 0.02), nh=20) * (0.7 + 0.3 * np.sin(2 * np.pi * 7 * t))
    return env_fade(norm(filt(s + 0.4 * rng.normal(0, 1, len(t)), "low", 500)), 0.3, 0.4)


def projector(d):
    t = tt(d)
    clk = ((t * 24) % 1 < 0.08).astype(float)
    s = filt(rng.normal(0, 1, len(t)) * clk, "band", (500, 4000)) + 0.25 * filt(rng.normal(0, 1, len(t)), "band", (100, 600))
    return env_fade(norm(s), 0.2, 0.3)


def steam(d=2.4):
    t = tt(d)
    s = filt(rng.normal(0, 1, len(t)), "band", (3000, 12000)) * np.exp(-t * 0.9) * np.clip(t / 0.08, 0, 1)
    return norm(s)


def creak(d=0.9, f0=180):
    t = tt(d)
    f = f0 * (1 + 0.4 * np.sin(2 * np.pi * 1.3 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    pulses = (np.sin(ph) > 0.97).astype(float)
    s = filt(pulses, "band", (300, 3000))
    return env_fade(norm(s), 0.08, 0.2)


def chain(d=1.0):
    t = tt(d)
    out = np.zeros(len(t))
    for x in np.sort(rng.uniform(0, d - 0.15, int(d * 14))):
        c = clank(rng.uniform(1800, 3200), 0.15, 0.8)
        i = int(x * SR)
        out[i:i + len(c)] += c[: len(out) - i] * rng.uniform(0.3, 1.0)
    return norm(out)


def bowed_metal(d, f0=110):
    t = tt(d)
    s = sum(a * np.sin(2 * np.pi * f0 * r * t + 3 * np.sin(2 * np.pi * 0.3 * t * r)) for r, a in ((1, 1), (2.41, 0.5), (3.87, 0.35), (5.2, 0.2)))
    return env_fade(norm(s), 0.8, 0.8)


def pencil(d=0.9):
    t = tt(d)
    s = filt(rng.normal(0, 1, len(t)), "band", (2500, 9000)) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 9 * t)))
    return env_fade(norm(s), 0.02, 0.1)


def steamer_horn(d=1.2):
    t = tt(d)
    s = saw(mtof(45), d, (0.0, 0.004), nh=12) + 0.6 * saw(mtof(52), d, (0.0, 0.003), nh=12)
    return env_fade(norm(filt(s, "band", (120, 1400))), 0.1, 0.35)


def ding():
    t = tt(1.2)
    return norm((np.sin(2 * np.pi * 1568 * t) + 0.4 * np.sin(2 * np.pi * 3136 * t)) * np.exp(-t * 4))


def tick_clock(f=1800):
    return tick(f)


def gen_typed(t0, text, cps=22.0):
    return [(t0 + k / cps, ch) for k, ch in enumerate(text)]


# ============================== SCORE (D minor, 100 bpm) ==============================
BEAT = 0.6


def put_pad(t0, t1, notes, gain, cutoff=1300):
    place(music, pad(notes, t1 - t0 + 1.2, cutoff), t0, gain)


def ostinato(t0, t1, root, gain=0.32, step=BEAT / 2, cut0=500, cut1=1500, oct_every=4):
    x, j = t0, 0
    while x < t1 - 0.05:
        cut = cut0 + (cut1 - cut0) * (x - t0) / max(0.1, t1 - t0)
        place(music, stereo(bass8(root + (12 if j % oct_every == oct_every - 1 else 0), 0.26, cut)), x, gain)
        x += step
        j += 1


def taikos(t0, t1, every=BEAT * 2, gain=0.4, accent=None):
    for k, x in enumerate(np.arange(t0, t1 - 0.05, every)):
        g = gain * (1.0 if (accent is None or k % accent == 0) else 0.6)
        place(music, verb(taiko(), IR_HALL, 0.35), x, g)


T = tt(DUR + 3)
drone = np.sin(2 * np.pi * mtof(26) * T) + 0.5 * np.sin(2 * np.pi * mtof(33) * T + 1) + 0.3 * saw(mtof(38), DUR + 3, (0, 0.004), 8)
drone = filt(drone, "low", 380) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.07 * T))
dl = np.interp(T, [0, 4.6, 9.4, 20.0, 24.0, 26.42, 26.5, 38.5, 43.3, 48.5, 56.9, 64.7, 68.0, DUR, DUR + 3],
               [1.0, 0.8, 0.6, 1.0, 1.3, 1.3, 0.4, 0.9, 0.6, 1.0, 0.6, 1.0, 0.7, 0.5, 0.0])
place(music, stereo(drone * dl), 0, 0.20)

# A — hook 0–4.6
put_pad(0.0, 4.6, [38, 45, 50, 53], 0.26, 800)
for x in np.arange(0.3, 2.25, 0.3):
    place(music, stereo(tick(2400)), x, 0.10 + 0.10 * x / 2.3)
place(music, verb(riser(1.6), IR_HALL, 0.4), 2.30 - 1.6, 0.30)
place(music, verb(piano(62, 3.0, 0.5), IR_HALL, 0.55), 2.30, 0.30)
# B — 4.6–9.42: questions, history
put_pad(4.6, 7.0, [50, 53, 57], 0.24, 1100)
put_pad(7.0, 9.42, [46, 50, 53], 0.24, 1000)
for tm, m in ((4.75, 74), (5.35, 77), (5.95, 81), (7.05, 70), (7.65, 74), (8.25, 77)):
    place(music, verb(piano(m, 3.0, 0.5), IR_HALL, 0.55), tm, 0.26)
place(music, verb(riser(1.2), IR_HALL, 0.4), 9.42 - 1.2, 0.22)
# C — 9.42–20.04: Kolkata, 1943, steel — pulse builds
prog_c = [(9.42, [50, 53, 57], 38), (11.08, [46, 50, 53], 34), (13.66, [43, 46, 50], 31), (17.0, [45, 49, 52], 33)]
for k, (t0, ch, b) in enumerate(prog_c):
    t1 = prog_c[k + 1][0] if k + 1 < len(prog_c) else 20.04
    put_pad(t0, t1, [c + 12 for c in ch], 0.20, 1500)
    ostinato(t0, t1, b, 0.34, BEAT / 2, 450 + 200 * k, 900 + 300 * k)
taikos(13.66, 20.0, BEAT * 2, 0.36)
x = 11.08
while x < 19.9:
    place(music, stereo(tick(6000) * (0.5 if round((x - 11.08) / 0.15) % 2 else 1.0), (rng.random() - 0.5) * 0.6), x, 0.04)
    x += BEAT / 4
# D — 20.04–26.42: the twist, tension
put_pad(20.04, 26.4, [38, 45, 50, 51], 0.30, 650)
ostinato(20.04, 24.0, 38, 0.22, BEAT, 300, 500, 99)
d = 2.4
t = tt(d)
cl = sum(np.sin(2 * np.pi * mtof(m) * (1 + 0.04 * t / d) * t) for m in (74, 75, 77, 80))
cl *= (0.6 + 0.4 * np.sin(2 * np.pi * 14 * t)) * (t / d) ** 1.5
place(music, verb(cl / 4, IR_HALL, 0.4), 24.0, 0.30)
place(music, verb(riser(1.3), IR_HALL, 0.4), 26.42 - 1.3, 0.30)
# E — 26.42–38.5: riveting — full drive
prog_e = [(26.42, [50, 53, 57], 38), (28.82, [46, 50, 53], 34), (31.22, [41, 45, 48], 29), (33.62, [48, 52, 55], 36), (36.02, [50, 53, 57], 38)]
for k, (t0, ch, b) in enumerate(prog_e):
    t1 = prog_e[k + 1][0] if k + 1 < len(prog_e) else 38.5
    put_pad(t0, t1, [c + 12 for c in ch], 0.22, 1900)
    ostinato(t0, t1, b, 0.36, BEAT / 4, 700, 1400, 4)
    xx, j = t0, 0
    arp = [ch[0] + 24, ch[1] + 24, ch[2] + 24, ch[1] + 24]
    while xx < t1 - 0.05:
        place(music, stereo(pluck(arp[j % 4], 0.4, 2600), 0.35 * (-1) ** j), xx, 0.10)
        xx += BEAT / 4
        j += 1
taikos(26.42, 38.4, BEAT, 0.38, accent=2)
for x in np.arange(26.42 + BEAT / 2, 38.4, BEAT):
    place(music, stereo(clank(2400, 0.25, 0.6), 0.4), x, 0.05)  # metallic off-beat
# F — 38.5–43.3: cooling diagram — breakdown
put_pad(38.5, 43.3, [43, 50, 53, 58], 0.26, 900)
for x in np.arange(38.5, 43.2, BEAT):
    place(music, stereo(tick(1500)), x, 0.10)
place(music, verb(piano(62, 4, 0.5), IR_HALL, 0.6), 38.6, 0.28)
place(music, verb(piano(65, 4, 0.45), IR_HALL, 0.6), 40.4, 0.26)
place(music, verb(piano(69, 4, 0.5), IR_HALL, 0.6), 41.35, 0.30)
# G — 43.3–48.48: build to the reveal
put_pad(43.3, 48.48, [50, 53, 57, 62], 0.24, 1500)
ostinato(43.3, 48.4, 38, 0.32, BEAT / 4, 500, 2000, 4)
taikos(43.3, 48.4, BEAT, 0.30)
place(music, verb(riser(1.6), IR_HALL, 0.4), 48.48 - 1.6, 0.34)
# H — 48.48–53.68: second feature — mystery
put_pad(48.48, 53.68, [43, 46, 50, 55], 0.26, 1100)
for tm, m in ((48.6, 74), (49.2, 70), (49.8, 67), (50.4, 74), (51.0, 72), (51.6, 70), (52.3, 69), (52.9, 65)):
    place(music, verb(piano(m, 3, 0.5), IR_HALL, 0.6), tm, 0.24)
# I — 53.68–56.94: no-pillar diagram
put_pad(53.68, 56.94, [46, 50, 53, 57], 0.24, 1300)
ostinato(53.68, 56.9, 34, 0.26, BEAT / 2, 500, 1000)
# J — 56.94–61.26: epic span
prog_j = [(56.94, [46, 50, 53, 58]), (58.14, [41, 45, 48, 53]), (59.34, [48, 52, 55, 60]), (60.24, [50, 53, 57, 62])]
for k, (t0, ch) in enumerate(prog_j):
    t1 = prog_j[k + 1][0] if k + 1 < len(prog_j) else 61.26
    put_pad(t0, t1, ch, 0.28, 2300)
    place(music, verb(piano(ch[0] - 12, 4, 0.6), IR_HALL, 0.5), t0, 0.30)
ostinato(56.94, 61.2, 38, 0.30, BEAT / 4, 800, 1800)
taikos(56.94, 61.2, BEAT, 0.34, accent=2)
# K — 61.26–64.68: confirmation
put_pad(61.26, 64.68, [50, 53, 57, 62], 0.24, 1600)
ostinato(61.26, 64.6, 38, 0.28, BEAT / 2, 600, 1200)
# L — 64.68–68.0: suspense before finale
put_pad(64.68, 68.0, [43, 46, 50], 0.26, 700)
place(music, verb(riser(1.6), IR_HALL, 0.4), 68.0 - 1.6, 0.34)
# M — 68.0–end: finale, resolves to D major
prog_m = [(68.0, [46, 50, 53, 58]), (69.64, [48, 52, 55, 60]), (71.45, [50, 54, 57, 62, 66])]
for k, (t0, ch) in enumerate(prog_m):
    t1 = prog_m[k + 1][0] if k + 1 < len(prog_m) else DUR + 1.5
    put_pad(t0, t1, ch, 0.30, 2300)
    place(music, verb(piano(ch[0] - 12, 4, 0.6), IR_HALL, 0.5), t0, 0.32)
taikos(68.0, 71.4, BEAT, 0.34, accent=2)
for k, m in enumerate((74, 78, 81, 86, 81, 78)):
    place(music, verb(piano(m, 3, 0.5), IR_HALL, 0.6), 71.45 + k * 0.3, 0.22)

# ============================== SFX ==============================
W1 = [whoosh(0.5, 250, 4000, -0.8, 0.8), whoosh(0.5, 300, 3600, 0.8, -0.8), whoosh(0.45, 200, 3000, -0.5, 0.6)]
for k, (s0, s1, kind, p, tr) in enumerate(SHOTS):
    if k == 0:
        continue
    near_imp = any(abs(s0 - i) < 0.35 for i in IMPACTS)
    if tr == "whip":
        place(sfx, verb(W1[k % 3], IR_ROOM, 0.2), s0 - 0.25, 0.45)
    elif tr == "zoom":
        place(sfx, verb(noise_sweep(0.45, 3000, 300, 0.5) * np.linspace(1, 0, int(0.45 * SR)) ** 1.5, IR_PLATE, 0.3), s0 - 0.05, 0.40)
        place(sfx, stereo(hit(0.8, 90)), s0, 0.22)
    elif tr == "flash" and not near_imp:
        place(sfx, verb(hit(1.2, 80), IR_HALL, 0.3), s0, 0.35)
    elif tr == "glitch":
        place(sfx, stereo(glitch(0.28), 0.2), s0, 0.32)
    elif tr == "paper":
        place(sfx, verb(paper_slide(0.4), IR_ROOM, 0.25), s0 - 0.08, 0.45)
    elif tr == "burn":
        place(sfx, verb(whoosh(0.7, 150, 1500, 0, 0), IR_HALL, 0.3), s0 - 0.3, 0.35)
    elif tr == "dissolve":
        place(sfx, verb(whoosh(0.9, 200, 1200, -0.3, 0.3), IR_HALL, 0.4), s0 - 0.4, 0.22)
    elif tr == "cut":
        place(sfx, verb(taiko(), IR_ROOM, 0.2), s0, 0.25)
for ti in IMPACTS:
    place(sfx, verb(braam(38 if ti < 70 else 43), IR_HALL, 0.45), ti, 0.42)
    place(sfx, verb(hit(2.2, 55), IR_HALL, 0.35), ti, 0.50)
# hook
place(sfx, verb(hit(3.0, 40), IR_HALL, 0.4), 0.02, 0.45)
place(sfx, verb(clank(380, 2.0), IR_HALL, 0.35), 2.30, 0.35)
place(sfx, verb(sumpad(anvil(), 0.6 * paper_pop()), IR_HALL, 0.3), 3.80, 0.45)
# river / boat 4.6–7.0, film projector 7.0–9.42
place(sfx, stereo(river(2.6)), 4.5, 0.30)
place(sfx, stereo(projector(2.5)), 7.0, 0.13)
place(sfx, stereo(crackle(2.4, 120)), 7.0, 0.10)
place(sfx, stereo(crowd(2.5)), 7.0, 0.10)
# map: paper + pin
place(sfx, verb(paper_slide(0.6), IR_ROOM, 0.2), 9.45, 0.35)
place(sfx, verb(sumpad(hit(0.6, 120) * 0.5, tick(2500) * 0.6), IR_ROOM, 0.3), 9.84, 0.45)
place(sfx, verb(chime(84), IR_HALL, 0.5), 9.86, 0.10)
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 9.82, 0.32)
place(sfx, verb(pencil(0.8), IR_ROOM, 0.2), 9.9, 0.16)
# traffic
place(sfx, stereo(engine(2.7)), 11.05, 0.20)
place(sfx, stereo(crowd(2.6)), 11.05, 0.10)
for x, f, pan in ((11.4, 420, -0.5), (12.3, 390, 0.4), (13.1, 450, -0.2)):
    place(sfx, verb(stereo(horn(0.3, f), pan), IR_HALL, 0.3), x, 0.10)
# 1943 roll
for k in range(16):
    place(sfx, stereo(tick(3000 + 200 * (k % 3))), 13.70 + k * 0.055, 0.14)
# construction: chains + creak + counter
place(sfx, verb(chain(1.2), IR_ROOM, 0.3), 17.1, 0.18)
place(sfx, verb(creak(1.0, 160), IR_ROOM, 0.3), 17.6, 0.16)
for k in range(22):
    place(sfx, stereo(tick(3600)), 17.55 + k * (1.55 / 22), 0.12)
place(sfx, verb(sumpad(hit(0.8, 90), 0.5 * clank(700, 0.6)), IR_HALL, 0.3), 19.10, 0.30)
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 19.45, 0.25)
# through the frame
place(sfx, verb(bowed_metal(4.0, 98), IR_HALL, 0.5), 20.04, 0.14)
for x in np.arange(20.3, 24.0, 0.85):
    place(sfx, stereo(heartbeat()), x, 0.26)
# nut-bolt graphic
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 24.05, 0.35)
place(sfx, verb(clank(900, 0.8), IR_ROOM, 0.3), 24.15, 0.18)
place(sfx, verb(clank(1300, 0.6), IR_ROOM, 0.3), 24.25, 0.15)
place(sfx, verb(whoosh(0.25, 800, 5000, -0.6, 0.6), IR_ROOM, 0.2), 24.95, 0.40)
place(sfx, verb(whoosh(0.25, 800, 5000, 0.6, -0.6), IR_ROOM, 0.2), 25.12, 0.40)
place(sfx, verb(hit(1.2, 70), IR_HALL, 0.3), 25.30, 0.35)
place(sfx, verb(hit(1.0, 100), IR_HALL, 0.3), 25.45, 0.30)
place(sfx, verb(clank(600, 1.0), IR_ROOM, 0.3), 25.9, 0.15)
# rivet reveal
place(sfx, verb(stereo(sparkle()), IR_PLATE, 0.5), 26.5, 0.10)
# fire: hot rivet
place(sfx, verb(whoosh(0.6, 120, 900, 0, 0), IR_ROOM, 0.3), 29.85, 0.30)
place(sfx, stereo(sizzle(1.8)), 30.0, 0.22)
place(sfx, verb(clank(1500, 0.4, 0.8), IR_ROOM, 0.2), 31.65, 0.22)  # tongs
place(sfx, stereo(sizzle(2.0)), 31.7, 0.20)
place(sfx, stereo(crackle(0.8, 600)), 32.6, 0.18)
# hammer
place(sfx, verb(anvil(), IR_HALL, 0.35), 35.10, 0.55)
place(sfx, stereo(crackle(1.2, 900)), 35.12, 0.30)
# pneumatic riveting
place(sfx, verb(stereo(pneumatic(3.0)), IR_ROOM, 0.25), 35.5, 0.26)
place(sfx, stereo(crackle(3.0, 700)), 35.5, 0.18)
# cooling
place(sfx, verb(steam(2.6), IR_ROOM, 0.3), 38.9, 0.22)
place(sfx, verb(creak(0.9, 140), IR_ROOM, 0.3), 41.1, 0.20)
place(sfx, verb(sumpad(hit(1.0, 70), 0.6 * clank(420, 1.0)), IR_HALL, 0.3), 41.95, 0.30)
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 41.35, 0.30)
# structure shots
place(sfx, verb(bowed_metal(3.0, 82), IR_HALL, 0.5), 43.3, 0.12)
place(sfx, stereo(river(2.4)), 46.2, 0.18)
place(sfx, verb(steamer_horn(1.1), IR_HALL, 0.4), 46.6, 0.10)
place(sfx, verb(noise_sweep(1.0, 5000, 200, 0.6), IR_HALL, 0.4), 48.48, 0.20)
# blueprint / glow nodes
place(sfx, verb(pencil(0.7), IR_ROOM, 0.2), 50.3, 0.16)
place(sfx, verb(hum(1.5, 120), IR_ROOM, 0.3), 52.22, 0.10)
for x in np.arange(52.3, 53.6, 0.12):
    place(sfx, verb(stereo(sparkle(), rng.uniform(-0.8, 0.8)), IR_PLATE, 0.6), x + rng.uniform(0, 0.08), 0.05)
# pillar diagram
place(sfx, verb(pencil(0.9), IR_ROOM, 0.2), 53.7, 0.22)
place(sfx, stereo(river(3.3)), 53.68, 0.18)
place(sfx, verb(steamer_horn(0.9), IR_HALL, 0.45), 54.9, 0.12)
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 54.62, 0.25)
place(sfx, verb(whoosh(0.22, 800, 5000, -0.6, 0.6), IR_ROOM, 0.2), 56.10, 0.35)
place(sfx, verb(whoosh(0.22, 800, 5000, 0.6, -0.6), IR_ROOM, 0.2), 56.25, 0.35)
place(sfx, verb(hit(1.0, 90), IR_HALL, 0.3), 56.2, 0.32)
# span measure
place(sfx, verb(noise_sweep(0.8, 600, 4000, 0.5) * np.linspace(0, 1, int(0.8 * SR)), IR_HALL, 0.3), 57.25, 0.18)
for k in range(14):
    place(sfx, stereo(tick(3300)), 59.45 + k * 0.057, 0.12)
place(sfx, stereo(river(4.3)), 56.94, 0.12)
# stamp + check
place(sfx, verb(sumpad(hit(0.8, 110), 0.7 * paper_pop()), IR_ROOM, 0.3), 64.12, 0.40)
place(sfx, verb(ding(), IR_HALL, 0.5), 64.25, 0.12)
# construction finale bed
place(sfx, verb(creak(1.4, 120), IR_HALL, 0.3), 65.0, 0.12)
place(sfx, verb(chain(1.0), IR_HALL, 0.3), 66.3, 0.10)
place(sfx, stereo(river(6.0)), 68.0, 0.14)
# caption pops / slides
for (t0, t1, style, text, *_r) in CAPS:
    if style == "pop":
        place(sfx, verb(paper_pop(), IR_ROOM, 0.2), t0, 0.28)
    elif style == "slide":
        place(sfx, verb(whoosh(0.35, 400, 3000, -0.3, 0.3), IR_ROOM, 0.2), t0 - 0.05, 0.25)
    elif style == "mask":
        place(sfx, verb(noise_sweep(0.4, 1500, 6000, 0.5) * np.linspace(1, 0, int(0.4 * SR)), IR_ROOM, 0.2), t0, 0.20)
    elif style == "fade":
        place(sfx, verb(stereo(sparkle()), IR_PLATE, 0.5), t0, 0.06)
place(sfx, verb(chime(86), IR_HALL, 0.6), 71.5, 0.12)
# typing
chars = []
for ci in range(len(CAPS)):
    chars += caption_chars(ci)
chars += gen_typed(38.5 + 0.2, "05 · THANDA HOTE HI") + gen_typed(38.5 + 1.3, "RIVET SIKUDTA HAI") + gen_typed(53.68 + 0.85, "NADI KE BEECH-BEECH")
for te, ch in chars:
    if ch != " ":
        place(sfx, verb(stereo(key_click(), rng.uniform(-0.25, 0.25)), IR_ROOM, 0.12), te, rng.uniform(0.10, 0.14))

# ============================== MIX ==============================
os.makedirs(f"{WORK}/sound", exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", VO, "-ac", "1", "-ar", str(SR), "-f", "f32le", f"{WORK}/sound/vo48.raw"], check=True)
vo = np.fromfile(f"{WORK}/sound/vo48.raw", np.float32).astype(np.float64)
vo = np.pad(vo, (0, max(0, N - len(vo))))[:N]
w = int(0.04 * SR)
r = np.sqrt(np.convolve(vo ** 2, np.ones(w) / w, "same"))
act = np.clip((20 * np.log10(r + 1e-6) + 42) / 14, 0, 1)
act = np.convolve(act, np.ones(int(0.3 * SR)) / int(0.3 * SR), "same")
music = filt(music, "high", 30)
music = norm(music, 1.0)
music *= (1 - 0.42 * act)[:, None]
sfx = filt(sfx, "high", 25)
sfx = norm(sfx, 1.0)
sfx *= (1 - 0.25 * act)[:, None]
L = int(DUR * SR)
bed = (music * 0.26 + sfx * 0.40)[:L]
bed[-int(0.7 * SR):] *= np.linspace(1, 0, int(0.7 * SR))[:, None] ** 2  # fade the bed only, never the VO
mix = bed + vo[:L, None]
pk = np.abs(mix).max()
if pk > 0.97:
    mix *= 0.97 / pk


def wav(path, x):
    p = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(p.tobytes())


wav(f"{WORK}/sound/mix.wav", mix)
wav(f"{WORK}/sound/music_stem.wav", music[:L] * 0.26)
wav(f"{WORK}/sound/sfx_stem.wav", sfx[:L] * 0.40)
print("ok", round(pk, 3))
