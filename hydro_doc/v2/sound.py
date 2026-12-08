"""v2 sound design: arranged score + layered, reverberated SFX, ducked under the untouched VO."""
import os
import subprocess
import sys
import wave

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edl import CAPS, DUR, IMPACTS, SHOTS, caption_chars

ROOT = os.path.dirname(os.path.abspath(__file__))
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


# ============================== SCORE ==============================
BEAT = 0.6  # 100 bpm


def put_pad(t0, t1, notes, gain, cutoff=1300):
    place(music, pad(notes, t1 - t0 + 1.2, cutoff), t0, gain)


# drone bed
t = tt(DUR + 3)
drone = np.sin(2 * np.pi * mtof(26) * t) + 0.5 * np.sin(2 * np.pi * mtof(33) * t + 1) + 0.3 * saw(mtof(38), DUR + 3, (0, 0.004), 8)
drone = filt(drone, "low", 400) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.05 * t))
dl = np.interp(t, [0, 6.8, 19, 24, 26.4, 26.7, 31, 46, 60, 70, 76, DUR + 3], [1, 0.8, 1, 1.2, 1.3, 0.2, 0.7, 0.6, 0.5, 0.6, 0.4, 0])
place(music, stereo(drone * dl), 0, 0.18)

# --- intro 0 – 6.86 (Dm, dark)
put_pad(0.0, 6.9, [50, 53, 57], 0.30, 900)
for k, (tm, m) in enumerate(((0.9, 74), (1.5, 77), (2.1, 81), (4.4, 74), (5.0, 76), (5.6, 77))):
    place(music, verb(piano(m, 3.0, 0.5), IR_HALL, 0.5), tm, 0.30)
# --- investigation 6.86 – 19.18: pulse ostinato + pads
prog = [(6.86, [50, 53, 57], 38), (9.52, [46, 50, 53], 34), (12.42, [43, 46, 50], 31), (15.78, [45, 49, 52], 33)]
for k, (t0, ch, b) in enumerate(prog):
    t1 = prog[k + 1][0] if k + 1 < len(prog) else 19.18
    put_pad(t0, t1, [c + 12 for c in ch], 0.20, 1600)
    x = t0
    j = 0
    while x < t1 - 0.05:
        cut = 400 + 1400 * (x - 6.86) / 12.3
        place(music, stereo(bass8(b + (12 if j % 4 == 3 else 0), 0.28, cut)), x, 0.40)
        x += BEAT / 2
        j += 1
x = 9.52
while x < 18.9:  # light 16th ticks
    place(music, stereo(tick(6000) * (0.5 if (round((x - 9.52) / 0.15)) % 2 else 1.0), (rng.random() - 0.5) * 0.6), x, 0.05)
    x += BEAT / 4
place(music, verb(riser(2.0), IR_HALL, 0.4), 18.20 - 2.0, 0.35)
# --- dark reveal 19.18 – 24.16
put_pad(19.18, 24.3, [38, 45, 50, 51], 0.30, 700)
place(music, verb(piano(62, 4, 0.5), IR_HALL, 0.6), 19.3, 0.3)
place(music, verb(piano(63, 4, 0.45), IR_HALL, 0.6), 21.2, 0.3)
# --- tension 24.16 – 26.55: tremolo string cluster rising
d = 2.4
t = tt(d)
cl = sum(np.sin(2 * np.pi * mtof(m) * (1 + 0.04 * t / d) * t) for m in (74, 75, 77, 80))
cl *= (0.6 + 0.4 * np.sin(2 * np.pi * 14 * t)) * (t / d) ** 1.5
place(music, verb(cl / 4, IR_HALL, 0.4), 24.16, 0.35)
# --- warm twist 26.62 – 31.10 (F – C – Dm – Bb)
warm = [(26.62, [53, 57, 60], [65, 69, 72, 77]), (27.86, [48, 52, 55], [64, 67, 72, 76]), (29.22, [50, 53, 57], [62, 65, 69, 74]), (30.2, [46, 50, 53], [62, 65, 70, 74])]
for k, (t0, ch, arp) in enumerate(warm):
    t1 = warm[k + 1][0] if k + 1 < len(warm) else 31.10
    put_pad(t0, t1, ch, 0.22, 1800)
    x, j = t0, 0
    while x < t1 - 0.05:
        place(music, verb(piano(arp[j % 4], 2.5, 0.55), IR_HALL, 0.45), x, 0.28)
        x += BEAT / 2
        j += 1
# --- explainer 31.10 – 46.10: pluck arpeggio + pulse, building; taiko after 40.56
exp_prog = [(31.10, [50, 53, 57], [62, 65, 69, 72], 38), (34.22, [46, 50, 53], [58, 62, 65, 69], 34), (37.0, [43, 46, 50], [55, 58, 62, 67], 31),
            (39.12, [45, 49, 52], [57, 61, 64, 69], 33), (40.56, [50, 53, 57], [62, 65, 69, 74], 38), (43.74, [46, 50, 53], [58, 62, 65, 70], 34)]
for k, (t0, ch, arp, b) in enumerate(exp_prog):
    t1 = exp_prog[k + 1][0] if k + 1 < len(exp_prog) else 46.10
    put_pad(t0, t1, [c + 12 for c in ch], 0.20, 1500)
    x, j = t0, 0
    while x < t1 - 0.05:
        br = 1500 + 2500 * (x - 31.1) / 15
        place(music, stereo(pluck(arp[j % 4] + (12 if j % 8 >= 6 else 0), 0.5, br), 0.35 * (-1) ** j), x, 0.16)
        if j % 2 == 0:
            place(music, stereo(bass8(b, 0.28, 700)), x, 0.32)
        x += BEAT / 4
        j += 1
for x in np.arange(40.56, 46.0, BEAT * 2):
    place(music, verb(taiko(), IR_HALL, 0.35), x, 0.45)
# --- reflective 46.10 – 60.53 (Bb – F – Gm – Dm)
ref = [(46.10, [46, 50, 53]), (49.90, [41, 45, 48]), (52.06, [43, 46, 50]), (55.84, [50, 53, 57]), (57.62, [46, 50, 53])]
mel = [(46.3, 74), (46.9, 72), (47.5, 70), (48.4, 69), (49.9, 72), (50.5, 69), (51.1, 65), (52.1, 67), (52.7, 70), (53.3, 74), (54.5, 72),
       (55.9, 69), (56.6, 65), (57.7, 70), (58.3, 69), (58.9, 65), (59.6, 62)]
for k, (t0, ch) in enumerate(ref):
    t1 = ref[k + 1][0] if k + 1 < len(ref) else 60.53
    put_pad(t0, t1, ch + [ch[0] + 12], 0.22, 1400)
    place(music, verb(piano(ch[0] - 12, 4, 0.5), IR_HALL, 0.5), t0, 0.3)
for tm, m in mel:
    place(music, verb(piano(m, 3, 0.55), IR_HALL, 0.55), tm, 0.28)
# --- build 60.53 – 69.89: string ostinato rising + soft taiko
bld = [(60.53, [50, 53, 57], 62), (63.57, [46, 50, 53], 58), (65.99, [48, 52, 55], 60), (67.77, [45, 49, 52], 57)]
for k, (t0, ch, o) in enumerate(bld):
    t1 = bld[k + 1][0] if k + 1 < len(bld) else 69.89
    put_pad(t0, t1, [c + 12 for c in ch], 0.24, 1800)
    x, j = t0, 0
    while x < t1 - 0.05:
        place(music, stereo(pluck(o + (0, 7, 12, 7)[j % 4], 0.35, 2500), 0.3 * (-1) ** j), x, 0.14)
        x += BEAT / 2
        j += 1
for x in np.arange(63.57, 69.8, BEAT * 2):
    place(music, verb(taiko(), IR_HALL, 0.4), x, 0.30)
place(music, verb(riser(1.6), IR_HALL, 0.4), 69.89 - 1.6, 0.30)
# --- climax 69.89 – end: Bb – C – Dm → D major hope
cl_prog = [(69.89, [46, 50, 53, 58]), (72.07, [48, 52, 55, 60]), (73.3, [50, 53, 57, 62]), (74.43, [50, 54, 57, 62, 66])]
for k, (t0, ch) in enumerate(cl_prog):
    t1 = cl_prog[k + 1][0] if k + 1 < len(cl_prog) else DUR + 1.5
    put_pad(t0, t1, ch, 0.30, 2200)
    place(music, verb(piano(ch[0] - 12, 4, 0.6), IR_HALL, 0.5), t0, 0.32)
for x in np.arange(69.89, 74.3, BEAT):
    place(music, verb(taiko(), IR_HALL, 0.4), x, 0.30 if int((x - 69.89) / BEAT) % 2 == 0 else 0.18)
for k, m in enumerate((74, 78, 81, 86, 81, 78, 74, 78, 81, 86)):
    place(music, verb(piano(m, 3, 0.5), IR_HALL, 0.6), 74.6 + k * 0.3, 0.25)

# ============================== SFX ==============================
W1 = [whoosh(0.5, 250, 4000, -0.8, 0.8), whoosh(0.5, 300, 3600, 0.8, -0.8), whoosh(0.45, 200, 3000, -0.5, 0.6)]
for k, (s0, s1, kind, p, tr) in enumerate(SHOTS):
    if k == 0:
        continue
    if tr == "whip":
        place(sfx, verb(W1[k % 3], IR_ROOM, 0.2), s0 - 0.25, 0.45)
    elif tr == "zoom":
        place(sfx, verb(noise_sweep(0.45, 3000, 300, 0.5) * np.linspace(1, 0, int(0.45 * SR)) ** 1.5, IR_PLATE, 0.3), s0 - 0.05, 0.40)
        place(sfx, stereo(hit(0.8, 90)), s0, 0.25)
    elif tr == "flash":
        if not any(abs(s0 - i) < 0.35 for i in IMPACTS):
            place(sfx, verb(hit(1.2, 80), IR_HALL, 0.3), s0, 0.35)
    elif tr == "glitch":
        place(sfx, stereo(glitch(0.28), 0.2), s0, 0.32)
    elif tr == "paper":
        place(sfx, verb(paper_slide(0.4), IR_ROOM, 0.25), s0 - 0.08, 0.45)
    elif tr == "burn":
        place(sfx, verb(whoosh(0.7, 150, 1500, 0, 0), IR_HALL, 0.3), s0 - 0.3, 0.35)
    elif tr == "cut":
        place(sfx, verb(taiko(), IR_ROOM, 0.2), s0, 0.35)
for ti in IMPACTS:
    place(sfx, verb(braam(38 if ti not in (72.07,) else 43), IR_HALL, 0.45), ti, 0.55 if ti else 0.45)
    place(sfx, verb(hit(2.2, 55), IR_HALL, 0.35), ti, 0.55)
# scene specific
place(sfx, verb(ash(1.4), IR_PLATE, 0.3), 2.9, 0.35)
place(sfx, verb(drip(), IR_ROOM, 0.3), 6.86 + 1.2, 0.0)
place(sfx, verb(sumpad(hit(0.6, 120) * 0.5, tick(2500) * 0.6), IR_ROOM, 0.3), 6.86 + 1.20, 0.45)  # pin lands
place(sfx, verb(chime(84), IR_HALL, 0.5), 6.86 + 1.22, 0.10)
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 6.86 + 0.6, 0.35)
for k in range(12):  # age counter ticks
    place(sfx, stereo(tick(3200)), 9.52 + 0.15 + k * 0.055, 0.18)
place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 9.55, 0.4)
for x in np.arange(10.94, 24.0, 0.85):
    place(sfx, stereo(heartbeat()), x, 0.32 if x < 19 else 0.42)
place(sfx, verb(mri_knock(2.2), IR_ROOM, 0.3), 13.66, 0.16)
place(sfx, verb(hum(4.9, 120), IR_ROOM, 0.2), 13.66, 0.06)
place(sfx, verb(noise_sweep(0.6, 800, 3000, 0.5), IR_ROOM, 0.2), 19.38, 0.18)
for k in range(2):
    place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 21.10 + 0.12 + 0.25 * k, 0.35)
for k in range(26):
    place(sfx, verb(stereo(bubble(), rng.uniform(-0.6, 0.6)), IR_ROOM, 0.35), 22.7 + rng.uniform(0, 1.4), 0.10)
place(sfx, verb(hit(2.5, 48), IR_HALL, 0.5), 24.21 + 0.3, 0.55)  # "?" slam
for k in range(2):
    place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 26.67 + 0.12 * k + 0.25, 0.4)
place(sfx, verb(chime(91), IR_HALL, 0.5), 27.07, 0.16)
for k in range(5):
    place(sfx, verb(paper_pop(), IR_ROOM, 0.2), 26.95 + 0.12 * k, 0.12)
place(sfx, verb(sumpad(hit(0.6, 110), 0.6 * paper_pop()), IR_ROOM, 0.3), 29.56, 0.55)  # stamp
d = 3.1
t = tt(d)
proj = filt(rng.normal(0, 1, len(t)), "band", (300, 4000)) * (0.6 + 0.4 * (np.sin(2 * np.pi * 24 * t) > 0))
place(sfx, stereo(norm(proj) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.3, 0, 1)), 31.10, 0.05)
for j in range(8):  # drips landing
    place(sfx, verb(drip(), IR_PLATE, 0.45), 36.04 + j * 0.3 + 0.5, 0.25)
for x in np.arange(40.56 + 0.22, 43.7, 2 * np.pi / 7):
    place(sfx, verb(hit(0.9, 45), IR_ROOM, 0.3), x, 0.30)
for x in np.arange(43.74, 46.1, 1 / 1.6):
    place(sfx, verb(hit(1.0, 40), IR_HALL, 0.3), x, 0.28)
place(sfx, verb(sand(2.1), IR_ROOM, 0.2), 49.95, 0.10)
for x in np.arange(49.95, 52.0, 0.5):
    place(sfx, verb(tick(2000), IR_ROOM, 0.3), x, 0.22)
for x in np.arange(52.1, 55.8, 0.11):
    place(sfx, verb(stereo(sparkle(), rng.uniform(-0.8, 0.8)), IR_PLATE, 0.6), x + rng.uniform(0, 0.08), 0.06)
for k in range(10):
    place(sfx, stereo(tick(2600)), 56.14 + k * 0.05, 0.16)
place(sfx, verb(hum(4.2, 90), IR_ROOM, 0.3), 63.57, 0.08)
place(sfx, stereo(glitch(0.5)), 66.0, 0.22)
for x in np.arange(69.95, 72.0, 0.09):
    place(sfx, verb(stereo(sparkle(), rng.uniform(-0.8, 0.8)), IR_PLATE, 0.6), x + rng.uniform(0, 0.08), 0.06)
for k in range(12):  # paper pieces flying in / landing
    st = 74.43 + 0.05 + 0.07 * k
    place(sfx, verb(whoosh(0.35, 600, 3000, rng.uniform(-1, 1), 0), IR_ROOM, 0.2), st, 0.12)
    place(sfx, verb(paper_pop(), IR_ROOM, 0.2), st + 0.8, 0.10)
place(sfx, verb(chime(86), IR_HALL, 0.6), 76.0, 0.12)
# typing
for ci in range(len(CAPS)):
    for te, ch in caption_chars(ci):
        if ch != " ":
            place(sfx, verb(stereo(key_click(), rng.uniform(-0.25, 0.25)), IR_ROOM, 0.12), te, rng.uniform(0.11, 0.16))

# ============================== MIX ==============================
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{ROOT}/../audio/vo.m4a", "-ac", "1", "-ar", str(SR), "-f", "f32le", f"{ROOT}/sound/vo48.raw"], check=True)
vo = np.fromfile(f"{ROOT}/sound/vo48.raw", np.float32).astype(np.float64)
vo = np.pad(vo, (0, max(0, N - len(vo))))[:N]
w = int(0.04 * SR)
r = np.sqrt(np.convolve(vo ** 2, np.ones(w) / w, "same"))
act = np.clip((20 * np.log10(r + 1e-6) + 42) / 14, 0, 1)
act = np.convolve(act, np.ones(int(0.3 * SR)) / int(0.3 * SR), "same")
music = filt(music, "high", 30)
music = norm(music, 1.0)
music *= (1 - 0.40 * act)[:, None]
sfx = norm(sfx, 1.0)
L = int(DUR * SR)
bed = (music * 0.24 + sfx * 0.42)[:L]
bed[-int(0.6 * SR):] *= np.linspace(1, 0, int(0.6 * SR))[:, None] ** 2  # fade the bed only, never the VO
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


wav(f"{ROOT}/sound/mix.wav", mix)
wav(f"{ROOT}/sound/music_stem.wav", music[:L] * 0.24)
wav(f"{ROOT}/sound/sfx_stem.wav", sfx[:L] * 0.42)
print("ok")
