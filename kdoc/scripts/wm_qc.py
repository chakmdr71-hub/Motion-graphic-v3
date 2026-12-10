import sys, numpy as np, cv2
sys.path.insert(0,"/home/user/Motion-graphic-v3/kdoc/scripts")
import render
from shots import SHOTS
tiles=[]
for i,(a,b,k,*_) in enumerate(SHOTS):
    if k.startswith("GFX"): continue
    fr=render.load_shot(i)[int((b-a)*15)]
    for (x0,y0) in ([(780,1600)] + ([(760,1560)] if k in render.STAR_AT else [])):
        pass
    crop=fr[1560:1920,700:1080]  # bottom-right incl. star zone
    t=cv2.resize(crop,(190,180)); cv2.putText(t,k[:11],(3,12),0,0.4,(255,255,0),1); tiles.append(t)
    render._cache.clear()
tiles+=[np.zeros_like(tiles[0])]*(-len(tiles)%8)
cv2.imwrite("/home/user/Motion-graphic-v3/kdoc/previews/wm_after.png",cv2.cvtColor(np.vstack([np.hstack(tiles[j:j+8]) for j in range(0,len(tiles),8)]),cv2.COLOR_RGB2BGR))
