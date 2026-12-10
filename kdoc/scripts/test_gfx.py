import numpy as np, cv2, sys
from scenes import GFX
from textfx import *
outs=[]
for name,dur,ts in [("map_sea",1.66,[0.3,1.0,1.6]),("map_network",4.24,[1.0,2.5,4.1]),("title",2.58,[1.5]),("recap",2.7,[2.6])]:
    for t in ts:
        f=GFX[name](t,dur).astype(np.float32)
        if name=="title":
            TextEvent(0,9,["Sach isse kahin"],"fade",(540,800),size=58).draw(f,1.0)
            TextEvent(0,9,["*ZYADA DILCHASP*"],"impact",(540,960),size=70,accent=AMBER).draw(f,1.0)
        outs.append(cv2.resize(np.clip(f,0,255).astype(np.uint8),(270,480)))
f=np.zeros((1920,1080,3),np.float32)+60
day_counter(f,1.5)
TextEvent(0,9,["Har din... *FLUSH*"],"pop",(540,1480),size=60,accent=AQUA).draw(f,1)
TextEvent(0,9,["*STEP 01*","Sabse pehle... ek *AJEEB* kaam"],"type",(80,330),"l",size=46,accent=AMBER,plate="card").draw(f,0.8)
TextEvent(0,9,["*PLASTIC*"],"pop",(260,1000),size=40,accent=AMBER,plate="pill").draw(f,1)
TextEvent(0,9,["*SEWAGE TREATMENT PLANT*"],"slide",(540,1200),size=44,accent=AQUA,plate="card").draw(f,1)
outs.append(cv2.resize(np.clip(f,0,255).astype(np.uint8),(270,480)))
cv2.imwrite("../previews/gfx_test.jpg",cv2.cvtColor(np.hstack(outs),cv2.COLOR_RGB2BGR))
