"""mode "track": finds the car or bike in each clip (6 looks per second) and writes out/tracks/ID.json as [time, [x, y, w, h, conf, kind], ...], all 0 to 1."""
import cv2,json,os,subprocess,sys
def run(clips,log):
    P=[sys.executable,'-m','pip','install','-q']
    subprocess.run(P+['torch','torchvision','--index-url','https://download.pytorch.org/whl/cpu'],check=True)
    subprocess.run(P+['ultralytics'],check=True)
    from ultralytics import YOLO
    m=YOLO('yolov8s.pt');os.makedirs('out/tracks',exist_ok=True)
    for i,p in clips.items():
        c=cv2.VideoCapture(p);f=c.get(5) or 30;W,H=c.get(3),c.get(4);st=max(1,round(f/6));n=0;R=[]
        while c.grab():
            if n%st==0:
                ok,g=c.retrieve()
                if ok:
                    s=960/max(g.shape[:2]);g=cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
                    b=m.predict(g,imgsz=640,conf=.2,classes=[2,3,5,7],verbose=False)[0].boxes
                    q=sorted([[round(float(v),3) for v in xy]+[round(float(k),2),int(z)] for xy,k,z in zip(b.xywhn,b.conf,b.cls)],key=lambda a:-a[2]*a[3])[:5]
                    R.append([round(n/f,2)]+q)
            n+=1
        json.dump({'w':W,'h':H,'fps':f,'dur':n/f,'t':R},open(f'out/tracks/{i}.json','w'));log.append(f'track {i}: {len(R)} looks, {n/f:.1f}s, {f:.0f}fps')
