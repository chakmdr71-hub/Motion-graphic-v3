"""Hinglish on-screen text, synced to word timestamps in docs/transcript_medium.json.
Normal words = Inter; *CAPS* = key points in Anton with accent glow.
Positions vary (top / centre / bottom / corners) inside 9:16 safe zones."""
from textfx import TextEvent as T, AQUA, AMBER, RED, GREEN, WHITE

TOP, MID, LOW = 330, 960, 1440
TEXTS = [
 # 0.0 hook  (day counter drawn separately, top-right)
 T(1.40, 4.40, ["Har din... *FLUSH*"], "pop", (540, LOW), size=62, accent=AQUA),
 T(3.10, 5.90, ["Kabhi socha hai?"], "fade", (540, TOP + 40), size=58),
 T(6.00, 7.36, ["Aakhir jaata", "*KAHAN* hai?"], "type", (540, MID), size=62, accent=RED),
 # map
 T(9.00, 10.50, ["Kya seedha phenk diya jaata hai?"], "type", (540, 1560), size=44, accent=RED, plate="card"),
 # title VFX
 T(10.70, 13.10, ["Sach isse kahin"], "fade", (540, 820), size=60),
 T(11.88, 13.10, ["*ZYADA DILCHASP*"], "impact", (540, 975), size=74, accent=AMBER),
 # flush -> pipes
 T(13.30, 15.65, ["Flush karte hi..."], "slide", (80, TOP), "l", size=50, accent=AQUA, plate="card"),
 T(16.10, 19.90, ["Vishaal *NETWORK*"], "slide", (80, 300), "l", size=52, accent=AQUA, plate="card"),
 T(18.45, 19.90, ["*SEWER SYSTEM*"], "impact", (540, 1420), size=76, accent=AQUA),
 # treatment plant
 T(21.80, 23.50, ["Shahar ka", "*SEWAGE TREATMENT PLANT*"], "slide", (80, 1420), "l", size=46, accent=AQUA, plate="card", caps_scale=1.5),
 # step 1
 T(24.30, 26.70, ["*STEP 01*", "Sabse pehle... ek *AJEEB* kaam"], "type", (80, 330), "l", size=48, accent=AMBER, plate="card"),
 # screening
 T(27.06, 29.95, ["*SCREENING*"], "glitch", (540, 300), size=66, accent=AMBER),
 T(27.70, 31.70, ["*PLASTIC*"], "pop", (270, 1080), size=40, accent=AMBER, plate="pill"),
 T(28.50, 31.70, ["*KAPDE*"], "pop", (790, 1260), size=40, accent=AMBER, plate="pill"),
 T(29.72, 31.70, ["*THOS CHEEZEIN*"], "pop", (540, 1470), size=40, accent=AMBER, plate="pill"),
 # grit
 T(31.90, 34.90, ["*GRIT CHAMBER*"], "type", (80, 300), "l", size=40, accent=AMBER, plate="card"),
 T(32.00, 34.90, ["*RET* aur bhaari *KAN*", "neeche baith jaate hain"], "rise", (540, 1450), size=48, accent=AMBER),
 # tanks
 T(35.40, 37.95, ["Bade *TANKS* mein"], "slide", (80, 1450), "l", size=54, accent=AQUA, plate="card"),
 # bacteria
 T(38.56, 40.30, ["*BACTERIA*"], "glitch", (540, MID), size=96, accent=GREEN),
 T(40.40, 42.40, ["Gandagi ko *TODTE* hain"], "fade", (540, 1460), size=56, accent=GREEN),
 # cleaner
 T(43.40, 44.68, ["Aur *SAAF*"], "pop", (540, TOP), size=66, accent=AQUA),
 # disinfection
 T(44.80, 48.25, ["*UV DISINFECTION*"], "glitch", (80, 300), "l", size=44, accent=AQUA, plate="card"),
 T(45.60, 48.25, ["Haanikaarak kan &", "*KEETANU KAM*"], "rise", (540, 1430), size=50, accent=AQUA),
 # testing & release
 T(48.60, 50.25, ["*TAY MAANAK*", "Quality check ho raha hai"], "type", (80, 320), "l", size=46, accent=GREEN, plate="card"),
 T(51.70, 53.45, ["Wapas *NADI* mein"], "slide", (80, 1450), "l", size=56, accent=AQUA, plate="card"),
 # irrigation
 T(53.60, 56.45, ["*SINCHAI*"], "pop", (540, 360), size=84, accent=GREEN),
 T(54.50, 56.45, ["aur doosre kaamon mein"], "fade", (540, 480), size=46),
 # sludge
 T(56.80, 59.90, ["*THOS KACHRA*"], "type", (80, 300), "l", size=44, accent=AMBER, plate="card"),
 T(58.75, 59.90, ["*ALAG* process"], "pop", (540, 1450), size=60, accent=AMBER),
 # biogas / compost
 T(61.15, 61.88, ["*BIOGAS*"], "impact", (540, 420), size=96, accent=AMBER),
 T(62.10, 63.50, ["*KHAAD*"], "pop", (540, 1430), size=90, accent=GREEN),
 # payoff
 T(63.80, 66.45, ["Aapka flush kiya paani"], "fade", (540, 380), size=54),
 T(65.50, 66.45, ["*GAAYAB NAHI HOTA*"], "impact", (540, 1450), size=78, accent=AQUA),
 # ending
 T(69.40, 71.95, ["Dobara", "*PARYAVARAN* mein"], "rise", (540, 1380), size=56, accent=GREEN),
]
