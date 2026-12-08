"""v2 edit decision list — every shot is cut against Whisper word timings of the VO."""
FPS = 30
W, H = 1080, 1920
DUR = 77.908

# (start, end, kind, params, transition_in)
#  kind 'img': params = (image, motion, look, [fx...])
#  kind 'gen': params = (generator name, options dict)
SHOTS = [
    # "Is insaan ke dimaag ka lagbhag 90% hissa gaayab tha"
    (0.00, 1.58, "img", (20, "in", "now", ["dust"]), "fadein"),
    (1.58, 2.82, "img", (13, "inFast", "cold", ["hud"]), "glitch"),
    (2.82, 4.32, "gen", ("disintegrate", {}), "zoom"),
    # "Phir bhi wo saamaanya zindagi jee raha tha"
    (4.32, 5.60, "img", (34, "panR", "warm", ["dust"]), "whip"),
    (5.60, 6.86, "img", (10, "in", "now", []), "whip"),
    # "2007 mein France ke ek aspataal mein"
    (6.86, 8.58, "gen", ("map", {}), "paper"),
    (8.58, 9.52, "img", (8, "down", "now", []), "whip"),
    # "44 saal ka aadmi halki pair ki kamzori ki shikayat lekar pahuncha"
    (9.52, 10.94, "gen", ("agecard", {}), "paper"),
    (10.94, 12.42, "img", (6, "in", "now", ["weak"]), "whip"),
    (12.42, 13.66, "img", (7, "out", "now", []), "zoom"),
    # "Doctors ne uska MRI scan kiya aur screen par jo dikha use dekhkar ve hairaan reh gaye"
    (13.66, 15.78, "img", (4, "in", "cold", ["scanpulse"]), "whip"),
    (15.78, 17.12, "img", (3, "inFast", "cold", []), "zoom"),
    (17.12, 18.18, "img", (21, "in", "cold", ["hud"]), "whip"),
    (18.18, 19.18, "img", (2, "inShake", "cold", []), "flash"),
    # "Uski khopdi ke andar dimaag ki jagah zyada tar hissa taral padarth se bhara tha"
    (19.18, 21.10, "img", (15, "in", "cold", ["hud", "ring"]), "glitch"),
    (21.10, 22.64, "img", (23, "out", "cold", ["tags"]), "whip"),
    (22.64, 24.16, "img", (24, "in", "cold", ["liquid"]), "zoom"),
    # "Lekin sabse chaunkaane waali baat ye thi"
    (24.16, 26.62, "gen", ("question", {}), "glitch"),
    # "Wo aadmi shaadishuda tha. Uske do bachche the aur wo sarkari naukri karta tha"
    (26.62, 28.08, "gen", ("couple", {}), "paper"),
    (28.08, 29.22, "img", (9, "in", "warm", ["dust"]), "whip"),
    (29.22, 31.10, "img", (11, "panL", "warm", ["stamp"]), "whip"),
    # "Uska dimaag bachpan se hi ek bimaari se prabhavit tha, jise hydrocephalus kehte hain"
    (31.10, 32.62, "img", (35, "in", "past", ["burn"]), "burn"),
    (32.62, 34.22, "img", (17, "in", "past", ["burn"]), "whip"),
    (34.22, 36.04, "img", (33, "inSlow", "cold", ["sweep"]), "flash"),
    # "Is bimaari mein dimaag ke andar zarurat se zyada taral jama hone lagta hai"
    (36.04, 38.50, "gen", ("paperbrain", {"cam": 0}), "paper"),
    (38.50, 40.56, "gen", ("paperbrain", {"cam": 1}), "cut"),
    # "Dheere dheere is dabaav ne ... khopdi ki deewaron ki taraf daba diya tha"
    (40.56, 43.74, "gen", ("paperbrain", {"cam": 2}), "cut"),
    (43.74, 46.10, "img", (1, "in", "cold", ["warp"]), "flash"),
    # "Lekin wo itne saalon tak kaise jee paaya"
    (46.10, 48.44, "img", (18, "down", "past", []), "whip"),
    # "Vaigyanikon ke mutaabik jab badlaav dheere dheere hota hai"
    (48.44, 49.90, "img", (22, "panL", "cold", []), "zoom"),
    (49.90, 52.06, "gen", ("hourglass", {}), "paper"),
    # "to dimaag kuch had tak apne kaam karne ke tareeke ko dhaal sakta hai"
    (52.06, 55.84, "gen", ("neural", {"tone": "cyan"}), "glitch"),
    # "Uska IQ 75 tha. Yaani uski zindagi poori tarah saamaanya nahi thi"
    (55.84, 57.62, "gen", ("iq", {}), "flash"),
    (57.62, 59.10, "img", (25, "in", "now", []), "whip"),
    (59.10, 60.53, "img", (26, "in", "now", []), "whip"),
    # "Ye maamla doctors ko ek badi baat samjhaata hai"
    (60.53, 62.57, "img", (14, "in", "cold", []), "zoom"),
    (62.57, 63.57, "img", (5, "out", "now", []), "whip"),
    # "Dimaag ki banaavat dekhkar hamesha ye andaaza nahi lagaya ja sakta"
    (63.57, 67.77, "gen", ("holo", {"tone": "cyan"}), "glitch"),
    # "ki insaan kitna kaam kar paayega"
    (67.77, 69.89, "img", (12, "inSlow", "warm", ["dust"]), "zoom"),
    # "Kyonki kabhi-kabhi insaani dimaag ki asli taakat uski banaavat mein nahi"
    (69.89, 72.07, "gen", ("neural", {"tone": "gold"}), "flash"),
    (72.07, 74.43, "gen", ("holo", {"tone": "gold"}), "zoom"),
    # "balki uski khud ko dhaalne ki kshamta mein chhupi hoti hai"
    (74.43, DUR, "gen", ("assemble", {}), "paper"),
]

# Hinglish caption chunks (start = first spoken word of the chunk); words flagged 1 are emphasised
CAPS = [
    (0.00, [("IS INSAAN KE", 0)]),
    (0.86, [("DIMAAG", 1), ("KA", 0)]),
    (1.58, [("LAGBHAG", 0), ("90%", 1)]),
    (2.82, [("HISSA", 0), ("GAAYAB", 1)]),
    (4.32, [("PHIR BHI", 0)]),
    (5.02, [("SAAMAANYA", 0), ("ZINDAGI", 1)]),
    (6.86, [("2007", 1), ("MEIN", 0)]),
    (8.04, [("FRANCE", 1), ("KE", 0)]),
    (8.58, [("EK", 0), ("ASPATAAL", 1)]),
    (9.52, [("44", 1), ("SAAL KA", 0)]),
    (10.48, [("AADMI", 0)]),
    (10.94, [("HALKI", 0), ("KAMZORI", 1)]),
    (12.42, [("SHIKAYAT", 1), ("LEKAR", 0)]),
    (13.66, [("DOCTORS NE", 0)]),
    (14.64, [("MRI", 0), ("SCAN", 1)]),
    (15.98, [("SCREEN PAR", 0)]),
    (16.56, [("JO", 0), ("DIKHA", 1)]),
    (17.56, [("DEKHKAR", 0)]),
    (18.06, [("VE", 0), ("HAIRAAN", 1)]),
    (19.18, [("USKI", 0), ("KHOPDI", 1)]),
    (20.22, [("ANDAR", 0)]),
    (20.58, [("DIMAAG KI", 0), ("JAGAH", 1)]),
    (21.56, [("ZYADA TAR", 0), ("HISSA", 0)]),
    (22.64, [("TARAL", 1), ("PADARTH", 0)]),
    (23.42, [("SE", 0), ("BHARA", 1), ("THA", 0)]),
    (24.16, [("LEKIN", 0), ("SABSE", 0)]),
    (24.92, [("CHAUNKAANE", 1), ("WAALI", 0)]),
    (25.74, [("BAAT", 0), ("YE THI", 0)]),
    (26.62, [("WO AADMI", 0)]),
    (27.08, [("SHAADISHUDA", 1)]),
    (28.08, [("USKE", 0), ("DO BACHCHE", 1)]),
    (29.22, [("AUR", 0), ("SARKARI", 0)]),
    (30.14, [("NAUKRI", 1), ("KARTA THA", 0)]),
    (31.10, [("USKA", 0), ("DIMAAG", 1)]),
    (31.82, [("BACHPAN", 1), ("SE HI", 0)]),
    (32.62, [("EK", 0), ("BIMAARI", 1)]),
    (33.38, [("PRABHAVIT", 0), ("THA", 0)]),
    (34.22, [("JISE", 0)]),
    (34.48, [("HYDROCEPHALUS", 1)]),
    (35.42, [("KEHTE HAIN", 0)]),
    (36.04, [("IS BIMAARI", 0), ("MEIN", 0)]),
    (37.00, [("DIMAAG KE", 0), ("ANDAR", 0)]),
    (37.92, [("ZARURAT SE", 0), ("ZYADA", 1)]),
    (39.12, [("TARAL", 1), ("JAMA", 0)]),
    (39.78, [("HONE LAGTA", 0), ("HAI", 0)]),
    (40.56, [("DHEERE", 0), ("DHEERE", 0)]),
    (41.26, [("IS", 0), ("DABAAV", 1), ("NE", 0)]),
    (42.08, [("USKE", 0), ("DIMAAG KE", 0)]),
    (42.98, [("UTAKON", 1), ("KO", 0)]),
    (43.84, [("KHOPDI KI", 0), ("DEEWAARON", 1)]),
    (45.00, [("TARAF", 0), ("DABA DIYA", 1)]),
    (46.10, [("LEKIN WO", 0)]),
    (46.58, [("ITNE", 0), ("SAALON", 1), ("TAK", 0)]),
    (47.56, [("KAISE", 1), ("JEE PAAYA?", 0)]),
    (48.44, [("VAIGYANIKON", 1), ("KE", 0)]),
    (49.26, [("MUTAABIK", 0)]),
    (49.90, [("JAB", 0), ("BADLAAV", 1)]),
    (50.68, [("DHEERE DHEERE", 1)]),
    (51.42, [("HOTA HAI", 0)]),
    (52.06, [("TO DIMAAG", 0)]),
    (52.46, [("KUCH HAD TAK", 0)]),
    (53.22, [("APNE", 0), ("KAAM", 1)]),
    (53.86, [("KARNE KE", 0), ("TAREEKE", 0)]),
    (54.76, [("KO", 0), ("DHAAL", 1)]),
    (55.26, [("SAKTA HAI", 0)]),
    (55.84, [("USKA", 0), ("IQ", 1)]),
    (56.60, [("75", 1), ("THA", 0)]),
    (57.62, [("YAANI", 0), ("USKI", 0)]),
    (58.12, [("ZINDAGI", 1)]),
    (58.70, [("POORI TARAH", 0)]),
    (59.36, [("SAAMAANYA", 0), ("NAHI", 1)]),
    (60.53, [("YE", 0), ("MAAMLA", 1)]),
    (61.19, [("DOCTORS KO", 0)]),
    (61.95, [("EK", 0), ("BADI", 1), ("BAAT", 0)]),
    (62.73, [("SAMJHAATA HAI", 0)]),
    (63.57, [("DIMAAG KI", 0), ("BANAAVAT", 1)]),
    (64.59, [("DEKHKAR", 0)]),
    (65.27, [("HAMESHA", 0), ("YE", 0)]),
    (65.99, [("ANDAAZA", 1), ("NAHI", 0)]),
    (66.71, [("LAGAYA", 0), ("JA SAKTA", 0)]),
    (67.77, [("KI", 0), ("INSAAN", 1)]),
    (68.45, [("KITNA", 0), ("KAAM", 1)]),
    (69.19, [("KAR PAAYEGA", 0)]),
    (69.89, [("KYONKI", 0)]),
    (70.17, [("KABHI-KABHI", 0)]),
    (70.87, [("INSAANI", 0), ("DIMAAG KI", 0)]),
    (72.07, [("ASLI", 0), ("TAAKAT", 1)]),
    (73.01, [("USKI", 0), ("BANAAVAT", 1)]),
    (73.89, [("MEIN", 0), ("NAHI", 1)]),
    (74.43, [("BALKI", 0)]),
    (74.77, [("USKI", 0), ("KHUD KO", 0)]),
    (75.61, [("DHAALNE", 1), ("KI", 0)]),
    (76.21, [("KSHAMTA", 1), ("MEIN", 0)]),
    (76.97, [("CHHUPI", 1), ("HOTI HAI", 0)]),
]
CAP_END = 77.85
TYPE_CPS = 32.0
TYPE_MAX = 0.40

# moments that get big hits in sound + camera shake
IMPACTS = [0.0, 3.52, 18.20, 34.48, 43.74, 56.60, 72.07]


def caption_chars(ci):
    t0, parts = CAPS[ci]
    text = " ".join(p for p, _ in parts)
    n = len(text)
    dt = min(1.0 / TYPE_CPS, TYPE_MAX / max(n, 1))
    return [(t0 + i * dt, ch) for i, ch in enumerate(text)]


def cap_end(ci):
    return CAPS[ci + 1][0] - 0.04 if ci + 1 < len(CAPS) else CAP_END
