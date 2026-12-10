import whisper,json,sys
m=whisper.load_model(sys.argv[1])
r=m.transcribe("audio/vo.m4a",word_timestamps=True,fp16=False,**({"language":sys.argv[3]} if len(sys.argv)>3 else {}))
print("LANG",r["language"])
for s in r["segments"]:
    print(f"[{s['start']:6.2f}-{s['end']:6.2f}] {s['text']}")
json.dump(r["segments"],open(sys.argv[2],"w"),ensure_ascii=False,indent=1)
