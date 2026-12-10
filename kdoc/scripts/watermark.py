"""Build inpaint masks for the 'Veo' text and sparkle mark (source 720x1280 -> 1080x1920)."""
import numpy as np, subprocess, cv2, sys, json, glob
sys.path.insert(0, "/home/user/Motion-graphic-v3/kdoc/scripts")
from shots import SRC, U, SHOTS
OUT = "/home/user/Motion-graphic-v3/kdoc/assets/masks/"
SPARKLE_CLIPS = ["pipecut", "sewermerge", "grit", "bubbles", "uv"]

def frames(path, t0=None, d=None, fps=8):
    a = (["-ss", str(t0)] if t0 is not None else []) + ["-i", path] + (["-t", str(d)] if d else [])
    raw = subprocess.run(["ffmpeg", "-v", "error", *a, "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 1280, 720).astype(np.float32)

def hpass(m): return m - cv2.GaussianBlur(m, (0, 0), 6)

if __name__ == "__main__":
    # --- Veo text: average high-pass of temporal means across all 32 clips
    acc = np.zeros((1280, 720), np.float32)
    files = sorted(glob.glob(U + "*.mp4"))
    for f in files:
        acc += hpass(frames(f, fps=4).mean(0))
    acc /= len(files)
    roi = np.zeros_like(acc); roi[1240:1275, 670:715] = 1
    veo = ((acc * roi) > 2.0).astype(np.uint8)
    veo = cv2.dilate(veo, np.ones((3, 3), np.uint8), iterations=2)
    print("veo mask px", veo.sum(), "bbox", np.argwhere(veo).min(0), np.argwhere(veo).max(0))
    cv2.imwrite(OUT + "veo_720.png", veo * 255)
    # --- sparkle: template from the strongest clip, then locate in each clip
    sp = {}
    for k in SPARKLE_CLIPS:
        st = [s for s in SHOTS if s[2] == k][0]
        m = hpass(frames(U + SRC[k], st[3], st[1] - st[0]).mean(0))
        sp[k] = m
    tpl_src = sp["bubbles"][1110:1215, 550:660]
    star = (tpl_src > 3.0).astype(np.uint8)
    ys, xs = np.where(star)
    print("star bbox (src)", xs.min() + 550, ys.min() + 1110, xs.max() + 550, ys.max() + 1110)
    tpl = tpl_src[ys.min() - 4:ys.max() + 5, xs.min() - 4:xs.max() + 5]
    smask = (tpl > 3.0).astype(np.uint8)
    smask = cv2.morphologyEx(smask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # fill star interior
    cnts, _ = cv2.findContours(smask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(smask, cnts, -1, 1, -1)
    smask = cv2.dilate(smask, np.ones((3, 3), np.uint8), iterations=3)
    res = {}
    for k, m in sp.items():
        area = m[1060:1260, 520:720]
        r = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        x, y = loc[0] + 520, loc[1] + 1060
        res[k] = [int(x), int(y), float(mx)]
        print(f"{k:12s} star at ({x},{y}) score {mx:.2f}")
    cv2.imwrite(OUT + "star_tpl_mask.png", smask * 255)
    json.dump(res, open(OUT + "star_pos.json", "w"))
