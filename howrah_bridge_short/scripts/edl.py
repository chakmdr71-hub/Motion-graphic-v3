"""Edit decision list for the Howrah Bridge short (9:16, 1080x1920, 30 fps).

Every time below is on the output timeline and comes from Whisper word timings
of the untouched Hindi voiceover (73.38 s). Reference clips are only trimmed,
re-timed (slow-motion where a moment is shorter than its line) and graded;
their own audio is never used.
"""
import os

W, H, FPS = 1080, 1920, 30
DUR = 74.6                      # VO ends 73.38; short musical tail + title hold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = "/root/.claude/uploads/97364489-cdab-5a99-bec1-7729754f73ea/"
VO = SRC_DIR + "53cee9f9-aaaaaaaaaaaaaaavbbb.m4a"
WORK = "/tmp/claude-0/s/999674903497/scratchpad/work"

# Clean window of every 720x1280 reference clip: rows 0..1110 exclude both
# generator marks (the sparkle at ~y1135+ and the "Veo" text at ~y1250+).
CLEAN_H = 1110

# (t0, t1, kind, params, transition-in)
#   vid params: clip-key, source start (s), speed, camera motion, grade look, x-centre (0..1 of clean window)
#   gen params: generator name
SHOTS = [
    (0.00, 2.30, "vid", ("3e0af825", 1.0, 1.0, "inSlow", "now", 0.5), "fadein"),     # Kya sach mein... vishal pul
    (2.30, 4.60, "vid", ("e53b24fb", 0.0, 0.62, "in", "steel", 0.5), "flash"),        # bina ek bhi NUT BOLT
    (4.60, 7.00, "vid", ("1a8abed4", 1.7, 1.0, "down", "now", 0.5), "whip"),          # yakeen karna mushkil
    (7.00, 9.42, "vid", ("96e97a19", 3.0, 1.0, "in", "past", 0.5), "burn"),           # kahani... hairan
    (9.42, 11.08, "gen", ("map",), "paper"),                                           # Kolkata ka mashhoor
    (11.08, 13.66, "vid", ("078a7875", 3.0, 1.0, "in", "now", 0.5), "zoom"),          # Howrah Bridge / Rabindra Setu
    (13.66, 17.00, "vid", ("bc572b29", 0.5, 1.0, "out", "warm", 0.5), "flash"),       # 1943
    (17.00, 20.04, "vid", ("d6c99e88", 0.05, 1.0, "panR", "past", 0.5), "whip"),      # 26,500 ton steel
    (20.04, 24.00, "vid", ("00250adc", 0.0, 1.0, "inSlow", "steel", 0.5), "zoom"),    # steel ka dhancha
    (24.00, 26.42, "gen", ("nutbolt",), "glitch"),                                     # aam nut-bolt ki jagah
    (26.42, 30.00, "vid", ("19264fc4", 2.1, 1.0, "in", "steel", 0.5), "flash"),       # HAZAARON RIVETS
    (30.00, 31.60, "vid", ("3fd31b97", 0.0, 0.75, "inFast", "fire", 0.5), "cut"),     # garam karke
    (31.60, 33.60, "vid", ("74fa9416", 0.0, 1.0, "in", "fire", 0.45), "cut"),         # chhed mein daala
    (33.60, 35.50, "vid", ("df59e02b", 2.6, 1.0, "hammer", "fire", 0.5), "whip"),    # hathode
    (35.50, 38.50, "vid", ("4a4767e1", 2.4, 1.0, "in", "fire", 0.5), "cut"),          # machinon se sira phailaya
    (38.50, 43.30, "gen", ("rivetcool",), "paper"),                                    # thanda -> mazboot pakad
    (43.30, 46.20, "vid", ("b8501de1", 0.0, 0.55, "panL", "steel", 0.5), "zoom"),      # chhote-chhote rivets
    (46.20, 48.48, "vid", ("58935efc", 3.0, 1.0, "out", "warm", 0.5), "dissolve"),    # vishal steel sanrachna
    (48.48, 50.18, "vid", ("ffe0e953", 0.0, 1.0, "inFast", "warm", 0.5), "whip"),     # ek aur khaasiyat
    (50.18, 52.22, "vid", ("846a5d76", 0.0, 0.6, "in", "blue", 0.5), "glitch"),       # balanced cantilever
    (52.22, 53.68, "vid", ("572b554c", 4.5, 1.0, "inSlow", "now", 0.5), "cut"),       # banaavat aisi hai
    (53.68, 56.94, "gen", ("pillar",), "paper"),                                       # beech mein koi pillar nahi
    (56.94, 61.26, "vid", ("f0a0ee64", 0.0, 1.0, "inSlow", "gold", 0.5), "burn"),     # 457 m
    (61.26, 64.68, "vid", ("52e6cc28", 0.0, 1.0, "in", "warm", 0.5), "whip"),         # sach hai
    (64.68, 68.00, "vid", ("08fb5308", 0.0, 0.48, "out", "warm", 0.5), "dissolve"),   # kamaal sirf nut-bolt ke bina nahi
    (68.00, DUR, "vid", ("e8749778", 1.2, 1.0, "out", "gold", 0.5), "flash"),         # hazaaron rivets + engineering
]

# Screen-shake / chromatic punch + braam in the score
IMPACTS = [2.30, 3.80, 14.60, 26.42, 35.10, 60.24, 64.12, 68.00]

GOLD = (0.97, 0.74, 0.27)
RED = (0.93, 0.22, 0.20)
WHITE = (0.97, 0.95, 0.91)
CYAN = (0.45, 0.86, 1.0)

# On-screen text (Hinglish, Roman capitals). (t0, t1, style, text, x, y, size, colour, extra)
#   styles: type (typewriter, mono, with key clicks), pop, slide, mask, fade, stamp
CAPS = [
    (0.25, 2.20, "type", "KYA SACH MEIN?", 90, 300, 54, GOLD, {}),
    (2.30, 4.55, "pop", "BINA EK BHI", 540, 560, 92, WHITE, {}),
    (3.22, 4.55, "pop", "NUT-BOLT?", 540, 690, 150, GOLD, {}),
    (11.10, 13.60, "slide", "HOWRAH BRIDGE", 540, 1330, 116, WHITE, {}),
    (11.75, 13.60, "type", "AAJ KA NAAM: RABINDRA SETU", 540, 1450, 42, GOLD, {"anchor": "mm"}),
    (14.80, 16.95, "fade", "BANKAR TAIYAAR", 540, 1060, 62, WHITE, {}),
    (19.45, 20.00, "pop", "TON STEEL", 540, 1475, 84, WHITE, {}),
    (22.55, 23.95, "type", "STEEL KA DHANCHA", 90, 300, 46, GOLD, {}),
    (26.42, 29.95, "mask", "HAZAARON", 540, 520, 130, WHITE, {}),
    (26.62, 29.95, "mask", "RIVETS", 540, 660, 170, GOLD, {}),
    (28.30, 29.95, "type", "RIVET = LOHE KI KEEL", 90, 1420, 44, WHITE, {}),
    (30.10, 31.55, "type", "01 · GARAM KARO", 90, 300, 48, GOLD, {}),
    (31.70, 33.55, "type", "02 · CHHED MEIN DAALO", 90, 300, 48, GOLD, {}),
    (33.70, 35.45, "type", "03 · HATHODE KI CHOT", 90, 300, 48, GOLD, {}),
    (35.60, 38.45, "type", "04 · SIRA PHAILAO", 90, 300, 48, GOLD, {}),
    (44.40, 46.15, "type", "CHHOTE-CHHOTE RIVETS", 90, 300, 46, GOLD, {}),
    (46.35, 48.40, "fade", "VISHAL STEEL SANRACHNA", 540, 1400, 58, WHITE, {}),
    (48.60, 50.10, "type", "EK AUR KHAASIYAT...", 540, 900, 54, GOLD, {"anchor": "mm"}),
    (50.65, 52.15, "slide", "BALANCED", 540, 760, 118, WHITE, {}),
    (50.95, 52.15, "slide", "CANTILEVER", 540, 885, 118, CYAN, {}),
    (58.15, 61.20, "fade", "MAIN SPAN", 540, 550, 46, WHITE, {}),
    (62.50, 64.62, "type", "SABSE MASHHOOR KHAASIYAT", 540, 1420, 44, WHITE, {"anchor": "mm"}),
    (64.12, 64.66, "stamp", "SACH HAI", 540, 820, 130, GOLD, {"check": True}),
    (65.70, 67.95, "type", "SIRF 'BINA NUT-BOLT' NAHI...", 540, 1420, 44, WHITE, {"anchor": "mm"}),
    (68.34, 71.35, "pop", "HAZAARON RIVETS", 540, 760, 94, WHITE, {}),
    (69.64, 71.35, "pop", "+ SHAANDAAR ENGINEERING", 540, 875, 60, GOLD, {}),
    (71.45, DUR, "mask", "HOWRAH BRIDGE", 540, 880, 108, WHITE, {"line": True}),
    (72.10, DUR, "fade", "1943 · KOLKATA", 540, 1010, 54, GOLD, {}),
]

TYPE_CPS = 22.0     # typewriter characters per second


def caption_chars(ci):
    """(time, char) of every typed character of caption ci (for key-click SFX)."""
    t0, t1, style, text = CAPS[ci][:4]
    if style != "type":
        return []
    return [(t0 + k / TYPE_CPS, ch) for k, ch in enumerate(text)]
