import sys, numpy as np, cv2
from render import render_frame, FPS
ts=[float(x) for x in sys.argv[2:]]
ims=[cv2.resize(render_frame(int(t*FPS)),(270,480),interpolation=cv2.INTER_AREA) for t in ts]
rows=[np.hstack(ims[i:i+8]+[np.zeros((480,270,3),np.uint8)]*(8-len(ims[i:i+8]))) for i in range(0,len(ims),8)]
cv2.imwrite(sys.argv[1],cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))
