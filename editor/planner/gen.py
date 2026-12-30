import json,sys,os,numpy as np
from specs import SP
TD=os.environ.get('TD','/home/claude/car-videos./out/tracks')
D32=[2,2,1,1,1,1,2,1,1,1,1,2,2,2,1,1,2,2,2,4]
D64=D32[:-1]+[2,2]+D32  # names starting with long- are 64 seconds
def load(i,kind):
    j=json.load(open(f'{TD}/{i}.json'));W,H=j['w'],j['h'];ts=np.array([r[0] for r in j['t']]);land=W>H
    want={3} if kind=='bike' else {2,5,7}
    P=[];last=None
    for r in j['t']:
        best=None;bs=0
        for x,y,w,h,c,k in r[1:]:
            if k not in want or w>1.01:continue
            a=(w*h)**.5*(.5+c);
            if last is not None:a*=np.exp(-abs(x-last[0])*1.2)
            if a>bs:bs=a;best=(x,y,w,h,c)
        if best is not None:last=best
        P.append(best)
    ok=np.array([p is not None for p in P])
    if ok.sum()<3:return dict(id=i,ts=ts,ok=ok*False,x=ts*0+.5,y=ts*0+.5,w=ts*0+.6,h=ts*0+.3,land=land,fps=j['fps'],dur=j['dur'],W=W,H=H)
    A=np.array([p if p else (0,)*5 for p in P])
    f=lambda k:np.interp(ts,ts[ok],A[ok,k])
    x,y,w,h=map(f,range(4))
    if kind=='bike':y=y-h*.22;h=h*1.45
    g=np.exp(-.5*(np.arange(-6,7)/2.0)**2);g/=g.sum();S=lambda v:np.convolve(np.pad(v,6,'edge'),g,'valid')
    return dict(id=i,ts=ts,ok=ok,x=S(x),y=S(y),w=S(w),h=S(h),land=land,fps=j['fps'],dur=j['dur'],W=W,H=H)
def build(name,seed):
    kind,cl,hook,mid,acc,o=SP.get(name) or SP[name.replace('long-','',1)];lng=name.startswith('long-');DUR=D64 if lng else D32;NS=len(DUR);LS=NS-1;R=np.random.default_rng(seed)
    cs=[load(i,kind) for i in cl]
    fs=6.0;tot=0
    for c,(i,rg) in zip(cs,cl.items()):
        t=c['ts'];al=np.zeros(len(t),bool)
        for a,b in(rg or [(0,c['dur'])]):al|=(t>=a)&(t<=b)
        al&=t<c['dur']-.15
        vis=c['w']*(3.16 if c['land'] else 1)           # width in screen widths at zoom 1
        near=np.convolve(c['ok'],np.ones(5),'same')>=2
        edge=np.clip(np.minimum(c['x']-c['w']*.25,1-c['x']-c['w']*.25)/.04,0,1)
        still=o.get('any') or False
        sc=np.where(near,np.clip(vis,0,1)**.8*(.4+.6*edge),0)
        if o.get('any') or i in o.get('all',()):sc=np.maximum(sc,.35)
        c['al']=al;c['sc']=sc;c['good']=al&(sc>.13);c['vis']=vis;tot+=c['good'].sum()/fs
    lo=lambda c:.45 if c['fps']>45 else .62
    if min(c['fps'] for c in cs)>90:lo=lambda c:.3
    sp0=np.clip(tot*.8/sum(DUR),0,1)
    slots=[0,2,LS]+[k for k in range(NS) if k not in(0,2,LS)];pick=[None]*NS
    used={c['id']:np.zeros(len(c['ts'])) for c in cs};cnt={c['id']:0 for c in cs};rep=0
    for s in slots:
        D=DUR[s];best=None
        for relax in(0,1):
            for c in cs:
                sp=float(np.clip(sp0,lo(c),1));
                if s==LS:sp=max(lo(c),sp*.7)
                L=D*sp;m=int(np.ceil(L*fs));n=len(c['ts'])
                share=c['good'].sum()/max(1,sum(q['good'].sum() for q in cs))
                for a in range(0,n-m):
                    sl=slice(a,a+m+1)
                    if not c['al'][sl].all():continue
                    u=used[c['id']][sl].max()
                    if relax==0 and u>0:continue
                    if c['good'][sl].mean()<.7:continue
                    if s==0 and o.get('first') and c['id']!=o['first'][0]:continue
                    if s==0 and o.get('first') and c['ts'][a]<o['first'][1]:continue
                    v=c['sc'][sl].mean()+R.uniform(0,.06)-.5*u-.35*max(0,cnt[c['id']]/NS-share)
                    for nb in(s-1,s+1):
                        if 0<=nb<NS and pick[nb]:
                            q=pick[nb]
                            if q[0]['id']==c['id']:v-=.06+(.12 if abs(q[1]-c['ts'][a])<1.5 else 0)
                    if best is None or v>best[0]:best=(v,c,a,m,sp,relax)
            if best:break
        if not best:raise SystemExit(f'{name}: not enough footage slot {s}')
        v,c,a,m,sp,rl=best;rep+=rl;used[c['id']][a:a+m]+=1;cnt[c['id']]+=1;pick[s]=(c,c['ts'][a],a,m,sp)
    shots=[]
    for s,(c,t0,a,m,sp) in enumerate(pick):
        D=DUR[s];sl=slice(a,a+m+1);vis=max(.05,np.quantile(c['vis'][sl],.8));vh=max(.05,np.quantile(c['h'][sl],.8))
        z=min(.82/vis,(.62 if kind=='car' or not c['land'] else .85)/vh)*R.uniform(.92,1.08)
        if c['land']:z=np.clip(z,o.get('zmin',.62) if kind=='car' else 1.0,1.25 if c['W']<2500 else 2.0)
        else:z=np.clip(z,1.0,1.45 if c['W']<1300 else 1.7 if c['W']<1600 else 2.1)
        if .86<z<1 :z=1.0
        z0,z1=(z,z*1.08) if R.random()<.6 else (z*1.08,z)
        if s==LS:z0,z1=z*1.1,z*.98 if z*.98>=1 or c['land'] else 1.0
        u=np.linspace(0,1,max(3,int(D*sp*6)+1));tt=t0+u*D*sp
        off=.03*(1 if not c['land'] else 1)
        path=[[round(float(p),3),round(float(np.interp(q,c['ts'],c['x'])),3),round(float(np.interp(q,c['ts'],c['y']))-off,3)] for p,q in zip(u,tt)]
        shots.append([c['id'],D,round(float(t0),2),round(sp,3),round(float(z0),3),round(float(z1),3),.5,.5,.5,.5,path])
    print(f"{name:15s} usable {tot:5.1f}s speed {sp0:.2f} repeats {rep} clips {cnt}")
    calls=[["SOUND ON","WAIT FOR IT"],["TURN IT","UP"],["VOLUME","TO MAX"],["HEADPHONES","ON"]][seed%4]
    return dict(mode='edit',name=name,accent=list(acc),music=f'music/{name}.m4a',clips=[{'id':i} for i in cl if cnt[i]],shots=shots,
        text=[[0,2,hook],[2,4,calls],[4,5,[["BOOM"],["LET'S GO"],["SEND IT"]][seed%3]],[18,20,mid],[sum(DUR)-4,sum(DUR),["FOLLOW","FOR MORE"]]]+([[36,37,["AGAIN"]]] if lng else []))
if __name__=='__main__':
    names=sys.argv[2:] or list(SP);L=list(SP);J=[build(n,L.index(n)+1) for n in names];json.dump(J,open(sys.argv[1],'w'))
