import subprocess,sys
sys.path.insert(0,"scripts"); from shots import *
rows=[]
for i,(a,b,k,t0,*_) in enumerate(SHOTS):
    if k.startswith("GFX"): continue
    d=b-a; outs=[]
    for j,f in enumerate([0,.33,.66,.98]):
        o=f"cache/v_{i:02d}_{j}.jpg"
        subprocess.run(["ffmpeg","-v","error","-y","-ss",str(min(t0+f*d,7.8)),"-i",U+SRC[k],"-frames:v","1","-vf",f"scale=150:-1,drawtext=text='{i}':fontcolor=yellow:fontsize=28:x=4:y=4","-update","1",o],check=True)
        outs.append(o)
    rows.append(outs)
args=[]
for r in rows:
    for o in r: args+=["-i",o]
n=len(rows)*4
lay="|".join(f"{(k%12)}*150_{(k//12)}*267".replace("*150","").replace("*267","") for k in range(n))
lay="|".join(f"{(k%12)*150}_{(k//12)*267}" for k in range(n))
subprocess.run(["ffmpeg","-v","error","-y",*args,"-filter_complex",f"xstack=inputs={n}:layout={lay}:fill=black","previews/trim_check.jpg"],check=True)
