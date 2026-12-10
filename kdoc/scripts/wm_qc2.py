import sys, numpy as np, cv2
sys.path.insert(0,"/home/user/Motion-graphic-v3/kdoc/scripts")
import render
from shots import SHOTS
tiles=[]
for i,(a,b,k,*_) in enumerate(SHOTS):
    if k.startswith("GFX"): continue
    fr=render.load_shot(i)
    for f in (0.1,0.6):
        im=fr[int((b-a)*30*f)][1620:1920,780:1080].copy()   # = src (520..720, 1080..1280)
        cv2.putText(im,f"{k[:10]} {f}",(3,14),0,0.45,(255,255,0),1); tiles.append(cv2.resize(im,(200,200)))
    render._cache.clear()
rows=[np.hstack(tiles[j:j+12]) for j in range(0,len(tiles),12)]
cv2.imwrite("/home/user/Motion-graphic-v3/kdoc/previews/wm_after2.jpg",cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))
