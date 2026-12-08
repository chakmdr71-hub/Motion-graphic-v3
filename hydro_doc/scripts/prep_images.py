"""Clean AI watermarks (bottom-right sparkle / 'AI' badge) and upscale references."""
import sys
from PIL import Image, ImageFilter, ImageDraw

SRC = "/tmp/claude-0/-home-user-Motion-graphic-v3/228662da-24b1-5282-95f3-8e586aaf22ce/images"
DST = "/home/user/Motion-graphic-v3/hydro_doc/assets"
USE = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
       20, 21, 22, 23, 24, 25, 26, 33, 34, 35, 36]
# regions (x0,y0,x1,y1) in 768x1376 source pixels
REGIONS = [(605, 1210, 678, 1285), (680, 1296, 750, 1354)]


def patch(im, box, dx=-90):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    src = im.crop((x0 + dx, y0, x1 + dx, y1))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((6, 6, w - 6, h - 6), 12, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(5))
    im.paste(src.filter(ImageFilter.GaussianBlur(1.2)), (x0, y0), mask)


for n in USE:
    im = Image.open(f"{SRC}/{n}.webp").convert("RGB")
    for r in REGIONS:
        patch(im, r)
    im = im.resize((1242, 2226), Image.LANCZOS)
    im.save(f"{DST}/img{n}.png")
    print(n, end=" ", flush=True)
