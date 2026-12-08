"""Original score + SFX, synthesised in numpy, mixed under the untouched voiceover."""
import os
import subprocess
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from timeline import CAPS, DUR, SHOTS, caption_chars

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SR = 48000
N = int(DUR * SR) + SR
T = np.arange(N) / SR
rng = np.random.default_rng(11)


def note(f):
    return 440.0 * 2 ** ((f - 69) / 12)


def lowpass(x, fc):
    X = np.fft.rfft(x, axis=0)
    fr = np.fft.rfftfreq(x.shape[0], 1 / SR)
    g = 1 / np.sqrt(1 + (fr / fc) ** 4)
    if X.ndim == 2:
        g = g[:, None]
    return np.fft.irfft(X * g, n=x.shape[0], axis=0)


def env(t0, t1, att=0.6, rel=0.8):
    e = np.zeros(N)
    i0, i1 = int(t0 * SR), min(N, int(t1 * SR))
    seg = T[i0:i1] - t0
    d = t1 - t0
    e[i0:i1] = np.clip(seg / att, 0, 1) * np.clip((d - seg) / rel, 0, 1)
    return e


music = np.zeros((N, 2))

# --- drone (A) with slow swell
dr = np.zeros(N)
for f, a in ((55, 1.0), (82.41, 0.5), (110, 0.35)):
    for h in range(1, 6):
        dr += a / h * np.sin(2 * np.pi * f * h * T + rng.random() * 6)
dr *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * T) ** 2
drone_lvl = np.interp(T, [0, 15, 31, 34.1, 34.5, 43, 52, 65, 70, DUR], [0.5, 0.6, 1.0, 1.2, 0.7, 0.9, 0.6, 0.8, 0.5, 0.2])
music += (dr * drone_lvl * 0.10)[:, None]

# --- string pad chords
CH = [  # (t0, t1, midi notes)
    (0.0, 6.9, [57, 60, 64]), (6.7, 13.7, [53, 57, 60]), (13.5, 19.3, [50, 53, 57]), (19.1, 26.6, [52, 56, 59]),
    (26.4, 34.2, [57, 58, 64]), (34.1, 43.9, [45, 52, 58, 60]), (43.7, 51.9, [50, 53, 56]),
    (51.8, 57.6, [57, 60, 64]), (57.4, 65.3, [53, 57, 60]), (65.1, 69.8, [55, 59, 62]),
    (69.7, 74.4, [53, 57, 60, 64]), (74.2, DUR + 1, [48, 55, 60, 64]),
]
pad = np.zeros((N, 2))
for t0, t1, ns in CH:
    e = env(t0, t1, 1.2, 1.2)
    i0, i1 = int(t0 * SR), min(N, int(t1 * SR))
    tt = T[i0:i1]
    for m in ns:
        f = note(m)
        for ch, det in ((0, 0.997), (1, 1.003)):
            s = np.zeros(i1 - i0)
            for h in range(1, 9):
                s += np.sin(2 * np.pi * f * det * h * tt + h) / h
            pad[i0:i1, ch] += s * e[i0:i1] / len(ns)
pad = lowpass(pad, 1400)
pad_lvl = np.interp(T, [0, 20, 33, 34.1, 36, 50, 60, 70, 76, DUR], [0.5, 0.7, 1.1, 0.4, 0.8, 0.7, 0.8, 1.1, 1.0, 0.0])
music += pad * pad_lvl[:, None] * 0.16

# --- piano-ish arpeggio
def pluck(t0, m, amp=1.0, pan=0.5):
    f = note(m)
    i0 = int(t0 * SR)
    L = min(int(2.5 * SR), N - i0)
    if L <= 0:
        return
    tt = np.arange(L) / SR
    s = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(4 * np.pi * f * tt) + 0.15 * np.sin(6 * np.pi * f * tt)) * np.exp(-tt * 2.6)
    s *= np.clip(tt / 0.004, 0, 1) * amp
    music[i0:i0 + L, 0] += s * (1 - pan) * 0.09
    music[i0:i0 + L, 1] += s * pan * 0.09


ARP = {0: [69, 72, 76, 72], 1: [65, 69, 72, 69], 2: [62, 65, 69, 65], 3: [64, 68, 71, 68]}
beat = 0.42
t = 0.4
while t < 26.4:
    ci = 0 if t < 6.8 else 1 if t < 13.6 else 2 if t < 19.2 else 3
    k = int(round(t / beat))
    pluck(t, ARP[ci][k % 4], 0.8, 0.35 + 0.3 * (k % 2))
    t += beat
PROG = [(51.9, [69, 72, 76, 81]), (57.5, [65, 69, 72, 77]), (65.2, [67, 71, 74, 79]), (69.8, [65, 69, 72, 76]), (74.3, [60, 64, 67, 72])]
for idx, (t0, ns) in enumerate(PROG):
    t1 = PROG[idx + 1][0] if idx + 1 < len(PROG) else DUR - 1.0
    t = t0
    k = 0
    while t < t1:
        pluck(t, ns[k % 4], 0.9 if t0 > 69 else 0.7, 0.3 + 0.4 * (k % 2))
        t += 0.36
        k += 1

# --- heartbeat pulse during the medical build
hb = np.zeros(N)
t = 15.8
while t < 43.7:
    for off, a in ((0, 1.0), (0.18, 0.6)):
        i0 = int((t + off) * SR)
        L = int(0.25 * SR)
        tt = np.arange(L) / SR
        hb[i0:i0 + L] += a * np.sin(2 * np.pi * (60 - 25 * tt) * tt) * np.exp(-tt * 18)
    t += 60 / (72 + 18 * (t - 15.8) / 28)
music += (hb * 0.35)[:, None]

# ---------------- SFX ----------------
sfx = np.zeros((N, 2))


def add(sig, t0, gain=1.0, pan=0.5):
    i0 = int(t0 * SR)
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    L = min(len(sig), N - i0)
    sfx[i0:i0 + L, 0] += sig[:L] * gain * (1 - pan) * 2 ** 0.5
    sfx[i0:i0 + L, 1] += sig[:L] * gain * pan * 2 ** 0.5


def whoosh(d=0.55, up=True):
    L = int(d * SR)
    n = rng.normal(0, 1, L)
    tt = np.linspace(0, 1, L)
    fc = 300 + 3500 * (tt if up else 1 - tt) ** 1.5
    # time-varying lowpass via one-pole in blocks
    out = np.zeros(L)
    y = 0.0
    for b in range(0, L, 256):
        a = 1 - np.exp(-2 * np.pi * fc[b] / SR)
        blk = n[b:b + 256]
        o = np.empty_like(blk)
        for j in range(len(blk)):
            y += a * (blk[j] - y)
            o[j] = y
        out[b:b + 256] = o
    e = np.sin(np.pi * tt) ** 1.5
    return out * e / (np.abs(out).max() + 1e-9)


def impact():
    L = int(2.2 * SR)
    tt = np.arange(L) / SR
    boom = np.sin(2 * np.pi * (70 * np.exp(-tt * 2) + 28) * tt) * np.exp(-tt * 1.6)
    crack = rng.normal(0, 1, L) * np.exp(-tt * 30)
    s = boom + 0.25 * lowpass(crack, 2500)
    return s / np.abs(s).max()


def riser(d):
    L = int(d * SR)
    tt = np.arange(L) / SR
    f = 120 * (1 + 7 * (tt / d) ** 2)
    ph = 2 * np.pi * np.cumsum(f) / SR
    s = (np.sin(ph) + 0.5 * np.sin(2.01 * ph)) * (tt / d) ** 2.2
    s += lowpass(rng.normal(0, 1, L), 4000) * (tt / d) ** 3 * 0.8
    return s / np.abs(s).max()


def click():
    L = int(0.035 * SR)
    tt = np.arange(L) / SR
    n = rng.normal(0, 1, L)
    hp = np.diff(n, prepend=0)
    f = rng.uniform(1800, 3200)
    s = hp * np.exp(-tt * 260) * 0.6 + np.sin(2 * np.pi * f * tt) * np.exp(-tt * 400) * 0.5
    s += np.sin(2 * np.pi * 180 * tt) * np.exp(-tt * 120) * 0.35  # key body
    return s / np.abs(s).max()


def zap():
    L = int(0.35 * SR)
    tt = np.arange(L) / SR
    s = np.sign(np.sin(2 * np.pi * (900 - 2000 * tt) * tt)) * np.exp(-tt * 9) * (rng.random(L) > 0.3)
    return lowpass(s, 5000)


W1 = whoosh(0.5, True)
W2 = whoosh(0.7, False)
IMP = impact()
for s0, s1, n, motion, trans, look in SHOTS[1:]:
    if trans == "whip":
        add(W1, s0 - 0.28, 0.32, 0.5)
    elif trans == "zoom":
        add(W2, s0 - 0.20, 0.26, 0.5)
    elif trans == "fade":
        add(W2, s0 - 0.35, 0.12, 0.5)
    elif trans == "flash":
        add(IMP, s0 - 0.01, 0.55)
    elif trans == "glitch":
        add(zap(), s0, 0.18)
add(riser(3.0), 34.10 - 3.0, 0.22)
add(riser(2.2), 65.18 - 2.2, 0.14)
# MRI knocking under the scanner shot
for k in range(int((29.2 - 26.5) / 0.125)):
    tk = 26.5 + k * 0.125
    L = int(0.06 * SR)
    tt = np.arange(L) / SR
    add(np.sign(np.sin(2 * np.pi * 420 * tt)) * np.exp(-tt * 60), tk, 0.05 if k % 4 else 0.08)
# typing
for ci in range(len(CAPS)):
    for te, ch in caption_chars(ci):
        if ch != " ":
            add(click(), te, rng.uniform(0.10, 0.15), rng.uniform(0.4, 0.6))

# ---------------- mix ----------------
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{ROOT}/audio/vo.m4a", "-ac", "1", "-ar", str(SR), "-f", "f32le", f"{ROOT}/audio/vo48.raw"], check=True)
vo = np.fromfile(f"{ROOT}/audio/vo48.raw", np.float32).astype(np.float64)
vo = np.pad(vo, (0, max(0, N - len(vo))))[:N]
# duck music under speech
w = int(0.05 * SR)
r = np.sqrt(np.convolve(vo ** 2, np.ones(w) / w, "same"))
act = np.clip((20 * np.log10(r + 1e-6) + 40) / 15, 0, 1)
act = np.convolve(act, np.ones(int(0.25 * SR)) / int(0.25 * SR), "same")
music *= (1 - 0.35 * act)[:, None]
music = music / (np.abs(music).max() + 1e-9) * 0.30
mix = music + sfx * 0.9 + vo[:, None] * 1.0
fo = int(1.0 * SR)
mix[-fo:] *= np.linspace(1, 0, fo)[:, None] ** 2  # tail only affects post-VO padding
mix = mix[: int(DUR * SR)]
pk = np.abs(mix).max()
if pk > 0.98:
    mix *= 0.98 / pk
pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
with wave.open(f"{ROOT}/sound/mix_raw.wav", "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(pcm.tobytes())
# stems for reuse
for name, sig in (("music", music), ("sfx", sfx)):
    p = (np.clip(sig[: int(DUR * SR)], -1, 1) * 32767).astype(np.int16)
    with wave.open(f"{ROOT}/sound/{name}.wav", "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(p.tobytes())
print("audio ok")
