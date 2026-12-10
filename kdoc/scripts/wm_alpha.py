"""Estimate the semi-transparent white overlay alpha (star + 'Veo') from all clips."""
import sys, glob, numpy as np, cv2, subprocess
sys.path.insert(0, "/home/user/Motion-graphic-v3/kdoc/scripts")
from watermark import frames, U
OUT = "/home/user/Motion-graphic-v3/kdoc/assets/masks/"
REG = {"star": (1110, 1215, 545, 655), "veo": (1240, 1280, 660, 715)}  # y0,y1,x0,x1 (src px)
est = {k: [] for k in REG}; wts = {k: [] for k in REG}
for f in sorted(glob.glob(U + "*.mp4")):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-vf", "fps=6", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 1280, 720, 3).astype(np.float32)
    m = fr.mean(0).mean(2)  # temporal mean luminance
    for k, (y0, y1, x0, x1) in REG.items():
        P = 12
        sub = m[y0 - P:min(1280, y1 + P), x0 - P:min(720, x1 + P)]
        mask = np.zeros(sub.shape, np.uint8); mask[P:P + (y1 - y0), P:P + (x1 - x0)] = 1
        # background estimate: smooth interpolation from the border ring
        bg = cv2.inpaint(np.clip(sub, 0, 255).astype(np.uint8), mask, 15, cv2.INPAINT_TELEA).astype(np.float32)
        bg = cv2.GaussianBlur(bg, (0, 0), 3)
        a = (sub - bg) / np.maximum(255 - bg, 1)
        w = ((255 - bg) / 255) ** 2 * (fr.std(0).mean(2)[y0 - P:min(1280, y1 + P), x0 - P:min(720, x1 + P)] < 25)
        est[k].append(a[P:P + (y1 - y0), P:P + (x1 - x0)]); wts[k].append(w[P:P + (y1 - y0), P:P + (x1 - x0)])
for k in REG:
    A = np.stack(est[k]); Wt = np.stack(wts[k]) + 1e-6
    # weighted mean of the clips with good contrast; robust: drop extreme
    alpha = (A * Wt).sum(0) / Wt.sum(0)
    alpha = np.clip(alpha, 0, 0.9)
    alpha[alpha < 0.03] = 0
    np.save(OUT + f"alpha_{k}.npy", alpha.astype(np.float32))
    print(k, "alpha max", alpha.max().round(3), "mean>0", alpha[alpha > 0].mean().round(3), "px", (alpha > 0).sum())
    cv2.imwrite(f"/home/user/Motion-graphic-v3/kdoc/previews/alpha_{k}.png", cv2.resize((alpha / max(alpha.max(), 1e-6) * 255).astype(np.uint8), None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
