"""Beat-cut editor. shot = [clip, out_seconds, src_start, speed, zoom0, zoom1, cx0, cy0, cx1, cy1]; clips with "hsv" follow the car by colour.
An optional 11th item is a path [[0 to 1 through the shot, centre x, centre y], ...] that the camera follows. Zoom under 1 (wide clips) shows more of the picture over a blurred background."""
import cv2,numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
W,H,FPS=1080,1920,30
def text(lines,acc):
    im=Image.new('RGBA',(W,520));d=ImageDraw.Draw(im);y=20
    for i,l in enumerate(lines):
        s=190
        while d.textlength(l,font=ImageFont.truetype('editor/Anton-Regular.ttf',s))>880:s-=4
        d.text((W/2,y),l,font=ImageFont.truetype('editor/Anton-Regular.ttf',s),anchor='mt',fill=(255,255,255) if i==0 else tuple(acc),stroke_width=9,stroke_fill=(0,0,0));y+=s+30
    a=np.array(im).astype(np.float32);return a[...,2::-1].copy(),a[...,3:]/255
def track(p,cfg,log):
    c=cv2.VideoCapture(p);f=c.get(5);lo,hi=np.array(cfg['hsv'][0]),np.array(cfg['hsv'][1]);y0,y1=cfg['band'];ks=np.array(cfg['keys'],float);xs=[];ys=[];n=0;hit=0
    while c.grab():
        if n%4==0:
            _,g=c.retrieve();g=cv2.resize(g,(270,480),interpolation=cv2.INTER_AREA);t=n/f;kx,ky=np.interp(t,ks[:,0],ks[:,1]),np.interp(t,ks[:,0],ks[:,2])
            m=cv2.inRange(cv2.cvtColor(g,cv2.COLOR_BGR2HSV),lo,hi);m[:int(y0*480)]=0;m[int(y1*480):]=0
            k,_,st,ce=cv2.connectedComponentsWithStats(cv2.dilate(m,np.ones((5,5),np.uint8)))
            b=max(range(1,k),key=lambda i:st[i,4]) if k>1 else 0
            if b and st[b,4]>700:kx,ky=ce[b][0]/270,ce[b][1]/480;hit+=1
            xs.append(kx);ys.append(ky)
        n+=1
    g=cv2.getGaussianKernel(15,3).ravel();P=lambda v:np.convolve(np.pad(np.array(v),7,'edge'),g,'valid');log.append(f'track hits {hit}/{len(xs)}')
    return np.arange(len(xs))*4/f,P(xs),P(ys)
def song(name,K,total,log):
    """Free song from ncs.io. Only cut to fit, never changed; the file itself is not saved in the repo. Returns path and start so the drop lands on beat 8."""
    p=f'/tmp/{name}.audio'
    q=subprocess.run(['curl','-sSL','--fail','-m','200','-A','Mozilla/5.0','-o',p,'-w','%{http_code} %{size_download} %{content_type}',f'https://ncs.io/api/download/{name}'],capture_output=True,text=True);log.append(f'song {name}: {q.stdout} {q.stderr[:200]}')
    raw=subprocess.run(['ffmpeg','-v','error','-i',p,'-ac','1','-ar','8000','-af','lowpass=f=140','-f','f32le','-'],capture_output=True).stdout
    x=np.frombuffer(raw,np.float32);h=80;e=np.sqrt((x[:len(x)//h*h].reshape(-1,h)**2).mean(1)+1e-9);d=len(e)/100;c=np.cumsum(np.r_[0,e]);m=lambda a,b:(c[int(b*100)]-c[int(a*100)])/((b-a)*100)
    cand=np.arange(4*K+.1,max(4*K+.2,d-total+4*K-.5),.05);best=max(cand,key=lambda t:m(t,min(d,t+8))-1.0*m(max(0,t-4),t))
    a=int((best-.35)*100);seg=np.diff(e[a:a+70]);drop=(a+int(np.argmax(seg)))/100
    log.append(f'song {name}: {d:.1f}s, drop at {drop:.2f}s, bass by 4s: '+' '.join(f'{m(i,i+4)/e.max():.2f}' for i in range(0,int(d)-4,4)));return p,max(0,drop-4*K)
def make(job,clips,log):
    K=120/job.get('bpm',120);tot=sum(s[1] for s in job['shots'])*K;au=['-i',job['music']] if 'song' not in job else None
    if au is None:mp,ms=song(job['song'],K,tot,log);au=['-ss',f'{ms:.3f}','-t',f'{tot:.3f}','-i',mp,'-map','0:v','-map','1:a','-af',f'afade=t=out:st={tot-1.2:.3f}:d=1.2']
    tr={str(c['id']):track(clips[str(c['id'])],c,log) for c in job['clips'] if 'hsv' in c}
    TX=[(a,b)+text(l,job['accent']) for a,b,l in job['text']];out=f"out/{job['name']}.mp4";lut=np.clip(255*((np.linspace(0,1,256)-.5)*1.1+.5),0,255).astype(np.uint8)
    ff=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 30 -i -'.split()+au+f'-c:v libx264 -preset medium -crf 22 -maxrate 7M -bufsize 14M -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart -shortest {out}'.split(),stdin=subprocess.PIPE)
    T0=0
    for s in job['shots']:
        cid,D,s0,sp,z0,z1,x0,y0,x1,y1=s[:10];path=np.array(s[10],float) if len(s)>10 else None;cid=str(cid);c=cv2.VideoCapture(clips[cid]);f=c.get(5);SW,SH=c.get(3),c.get(4);c.set(1,round(s0*f));cur=round(s0*f)-1;fr=None;N=round((T0+D)*K*FPS)-round(T0*K*FPS)
        for k in range(N):
            want=int((s0+k/FPS/K*sp)*f)
            while cur<want or fr is None:
                if not c.grab():break
                cur+=1
                if cur>=want or fr is None:
                    ok,g=c.retrieve();fr=g if ok else fr
            t=T0+k/FPS/K;p=k/N;big=t>=4 and t%4<.5;ph=t%.5;z=z0+(z1-z0)*p;sx=0
            if t>=4:z*=1+(.13 if big else .06)*np.exp(-ph/.08);sx=(.016 if big else .006)*np.exp(-ph/.06)*np.sin(t*90)
            if path is not None:cx,cy=np.interp(p,path[:,0],path[:,1]),np.interp(p,path[:,0],path[:,2])
            elif cid in tr:a,bx,by=tr[cid];st=s0+k/FPS/K*sp;cx,cy=np.interp(st,a,bx),np.interp(st,a,by)-.03
            else:cx,cy=x0+(x1-x0)*p,y0+(y1-y0)*p
            sc=max(W/SW,H/SH)*z;w,h=W/sc,H/sc;X=np.clip((cx+sx)*SW-w/2,0,SW-w);Y=np.clip(cy*SH-h/2,0,SH-h) if h<=SH else (SH-h)/2
            o=cv2.LUT(cv2.warpAffine(fr,np.float32([[sc,0,-X*sc],[0,sc,-Y*sc]]),(W,H),flags=cv2.INTER_AREA if sc<1 else cv2.INTER_CUBIC),lut)
            if h>SH+1:
                y0b=int(np.ceil(-Y*sc))+1;y1b=int((SH-Y)*sc)-1
                b=cv2.resize(fr,(96,54),interpolation=cv2.INTER_AREA)[:,33:63];b=cv2.GaussianBlur(cv2.resize(cv2.GaussianBlur(b,(0,0),2),(W,H),interpolation=cv2.INTER_CUBIC),(0,0),12)
                b=(b*.45).astype(np.uint8);b[y0b:y1b]=o[y0b:y1b];o=b
            if t>=4 and k<3:o=cv2.addWeighted(o,1,np.full_like(o,255),.4*(1-k/3),0)
            for a,b,rgb,al in TX:
                if a<=t<b:
                    u=min(1,(t-a+.03)/.12);M=cv2.getRotationMatrix2D((W/2,200),0,1.35-.35*u);R=cv2.warpAffine(rgb,M,(W,520));A=(cv2.warpAffine(al,M,(W,520))*u)[...,None];q=o[250:770].astype(np.float32);o[250:770]=(q*(1-A)+R*A).astype(np.uint8)
            ff.stdin.write(o.tobytes())
        T0+=D
    ff.stdin.close();ff.wait();log.append(f'{out} {T0*K:.1f}s')
    subprocess.run(['ffmpeg','-v','error','-y','-i',out,'-vf','fps=1,scale=180:-1,tile=16x2','-frames:v','1','-q:v','4',f"out/check-{job['name']}.jpg"])
