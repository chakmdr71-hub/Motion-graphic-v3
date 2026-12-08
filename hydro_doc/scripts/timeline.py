"""Edit decision list: shots, captions. Cut points sit on measured pauses in the VO."""
FPS = 30
W, H = 1080, 1920
DUR = 77.908

# (start, end, image id or 'MG', motion, transition-in, look)
SHOTS = [
    (0.00, 4.18, 20, "in", "fadein", "now"),
    (4.18, 6.74, 10, "panL", "whip", "now"),
    (6.74, 9.48, 11, "in", "zoom", "now"),
    (9.48, 13.56, 9, "out", "fade", "warm"),
    (13.56, 15.78, 34, "panR", "whip", "warm"),
    (15.78, 19.12, 6, "in", "zoom", "now"),
    (19.12, 22.62, 8, "down", "fade", "now"),
    (22.62, 26.44, 7, "in", "whip", "now"),
    (26.44, 29.20, 4, "in", "zoom", "cold"),
    (29.20, 31.02, 3, "panR", "glitch", "cold"),
    (31.02, 34.10, 2, "inFast", "zoom", "cold"),
    (34.10, 37.38, 13, "inShake", "flash", "cold"),
    (37.38, 40.44, 23, "in", "whip", "cold"),
    (40.44, 43.76, 1, "out", "flash", "cold"),
    (43.76, 46.58, "MG", "", "glitch", "cold"),
    (46.58, 48.38, 33, "in", "fade", "cold"),
    (48.38, 51.88, 22, "panL", "whip", "cold"),
    (51.88, 55.40, 35, "in", "fade", "past"),
    (55.40, 57.50, 36, "out", "zoom", "past"),
    (57.50, 60.42, 19, "up", "flash", "cold"),
    (60.42, 63.42, 17, "in", "fade", "past"),
    (63.42, 65.18, 18, "down", "whip", "past"),
    (65.18, 67.72, 26, "in", "flash", "now"),
    (67.72, 69.74, 25, "panR", "whip", "now"),
    (69.74, 72.00, 14, "in", "fade", "cold"),
    (72.00, 74.28, 5, "out", "zoom", "now"),
    (74.28, DUR, 12, "inSlow", "fade", "warm"),
]

# (start, [(text, emphasised)])  — Hinglish, caps, 2–3 words
CAPS = [
    (0.10, [("EK AAM", 0), ("AADMI", 1)]),
    (1.40, [("BILKUL", 0), ("NORMAL", 1)]),
    (4.30, [("FRANCE,", 0), ("2007", 1)]),
    (6.85, [("SARKARI", 0), ("NAUKRI", 1)]),
    (9.60, [("SHAADI", 0), ("SHUDA", 1)]),
    (11.05, [("DO", 0), ("BACHCHE", 1)]),
    (13.65, [("ROZ KI", 0), ("ZINDAGI", 1)]),
    (15.90, [("PAIRON MEIN", 0), ("KAMZORI", 1)]),
    (17.25, [("CHALNA", 0), ("MUSHKIL", 1)]),
    (19.20, [("PAHUNCHA", 0), ("HOSPITAL", 1)]),
    (20.60, [("SAB", 0), ("NORMAL?", 1)]),
    (22.70, [("JAANCH", 1), ("SHURU", 0)]),
    (24.10, [("KUCH TOH", 0), ("GADBAD", 1)]),
    (26.52, [("BRAIN", 0), ("SCAN", 1)]),
    (29.28, [("REPORT", 0), ("AAYI", 0)]),
    (31.10, [("DOCTORS", 0), ("HAIRAAN", 1)]),
    (34.18, [("DIMAAG", 0), ("GAYAB?", 1)]),
    (37.45, [("NORMAL", 0), ("VS", 0), ("USKA", 1)]),
    (40.52, [("SIRF", 0), ("PAANI", 1)]),
    (43.85, [("HYDROCEPHALUS", 1)]),
    (46.65, [("PAANI KA", 0), ("DABAAV", 1)]),
    (48.45, [("DOCTORS NE", 0), ("KHOJA", 1)]),
    (49.90, [("ASLI", 0), ("WAJAH", 1)]),
    (51.95, [("BACHPAN", 1), ("MEIN", 0)]),
    (52.95, [("YAHI", 0), ("BIMARI", 1)]),
    (55.45, [("SHUNT", 1), ("SURGERY", 0)]),
    (57.58, [("PAANI", 0), ("BAHAR", 1)]),
    (58.75, [("NALI", 1), ("LAGAYI", 0)]),
    (60.50, [("14 SAAL", 1), ("KI UMAR", 0)]),
    (63.48, [("SHUNT", 0), ("HATAYA", 1)]),
    (65.25, [("IQ SIRF", 0), ("75", 1)]),
    (67.78, [("PHIR", 0), ("BHI", 0)]),
    (68.48, [("SAB", 0), ("NORMAL", 1)]),
    (69.80, [("DIMAAG NE", 0), ("KHUD KO", 0)]),
    (70.85, [("BADAL", 1), ("DIYA", 0)]),
    (72.05, [("NEURO", 0), ("PLASTICITY", 1)]),
    (74.35, [("DIMAAG KA", 0), ("CHAMATKAR", 1)]),
]
CAP_END = 77.3
TYPE_CPS = 28.0
TYPE_MAX = 0.55  # typing never takes longer than this


def caption_chars(ci):
    """Return list of (time, char) reveal events for caption ci."""
    t0, parts = CAPS[ci]
    text = " ".join(p for p, _ in parts)
    n = len(text)
    dt = min(1.0 / TYPE_CPS, TYPE_MAX / max(n, 1))
    return [(t0 + i * dt, ch) for i, ch in enumerate(text)]
