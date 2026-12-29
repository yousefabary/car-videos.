"""python3 music.py OUT.m4a SEED : new 32 second (or: OUT SEED 64 for 64 seconds), 120 BPM track with heavy bass. Drop at 4 s, booms every 4 s. The seed picks style, key, melody and drums."""
import numpy as np,sys,subprocess,os
from scipy.io import wavfile
from scipy.signal import butter,lfilter
out,seed=sys.argv[1],int(sys.argv[2]);sr=44100;T=float(sys.argv[3]) if len(sys.argv)>3 else 32.0;n=int(sr*T);R=np.random.default_rng(1000+seed);mix=np.zeros(n+sr*3);bt=.5
STY=['phonk','trap','house','synth','club'][seed%5]
def add(t,s,g=1):
    i=int(t*sr);e=min(len(mix),i+len(s));mix[i:e]+=g*s[:e-i]
tt=lambda d:np.arange(int(d*sr))/sr
def filt(x,f,k):b,a=butter(2,f,k,fs=sr);return lfilter(b,a,x)
N=lambda t:R.standard_normal(len(t))
m=lambda k:440*2**((k-69)/12)
kf,kd=R.uniform(44,54),R.uniform(.1,.18)
t=tt(.4);kick=np.tanh(R.uniform(2.5,4)*np.sin(2*np.pi*(kf*t+110*.035*(1-np.exp(-t/.035))))*np.exp(-t/kd))
t=tt(.25);clap=filt(N(t),[R.uniform(700,1300),R.uniform(4500,7000)],'band')*np.exp(-t/R.uniform(.05,.09))*1.3
t=tt(.06);hat=filt(N(t),7500,'high')*np.exp(-t/R.uniform(.01,.02))
t=tt(.25);oh=filt(N(t),6500,'high')*np.exp(-t/.09)
drive=R.uniform(2,3.6)
def bass(f,d,sl=0):
    t=tt(d);ph=2*np.pi*(f*t+sl*f*.5*t*t/d);return np.tanh(drive*(np.sin(ph)+.18*np.sin(2*ph)))*np.minimum(1,(d-t)/.03)*np.minimum(1,t/.005)
def bell(f,d=.3):
    t=tt(d);s=np.sign(np.sin(2*np.pi*f*t))+np.sign(np.sin(2*np.pi*f*1.48*t));return filt(s,[400,4500],'band')*np.exp(-t/.09)
def saw(f,d,c=2600,a=.18):
    t=tt(d);s=sum(2*((f*x*t)%1)-1 for x in(.994,1,1.007))/3;return filt(s,c,'low')*np.exp(-t/a)*np.minimum(1,t/.004)
def pluck(f,d=.35):
    t=tt(d);return (np.sin(2*np.pi*f*t+2.2*np.exp(-t/.05)*np.sin(4*np.pi*f*t)))*np.exp(-t/.13)
def pad(ks,d):
    t=tt(d);s=sum(sum(2*((m(k)*x*t)%1)-1 for x in(.996,1.004)) for k in ks)/(2*len(ks));return filt(s,900,'low')*np.minimum(1,t/.25)*np.minimum(1,(d-t)/.3)
base=int(R.integers(26,34));SC=[[0,2,3,5,7,8,10],[0,1,3,5,7,8,10],[0,3,5,6,7,10,12]][int(R.integers(0,3))]
deg=lambda i:SC[i%7]+12*(i//7)
prog=[[0,0,5,6],[0,3,4,0],[0,5,3,4],[0,6,5,4],[0,2,5,6],[0,0,3,2]][int(R.integers(0,6))]
fold=lambda k:k if k<=base+7 else k-12
roots=[fold(base+deg(p)) for p in prog]*8
def motif():
    st=sorted(R.choice(np.arange(1,16),int(R.integers(5,9)),replace=False));w=int(R.integers(0,5));o=[]
    for s in [0]+list(st):o.append((s*.25,w));w=int(np.clip(w+R.integers(-2,3),0,9))
    return o
A,B=motif(),motif();up=base+(48 if STY in('phonk','club') else 36)
V={'phonk':(bell,.3),'trap':(pluck,.3),'house':(lambda f:saw(f,.3,3200,.14),.3),'synth':(lambda f:saw(f,.45,2200,.22),.32),'club':(bell,.24)}[STY]
fill=R.choice([1.0,1.5,2.5,3.25],2,replace=False);brk=9
bp={'phonk':[(0,.7),(1.5,.45),(2.5,.7)],'trap':[(0,1.1),(1.75,.35),(2.5,.6)],'house':[(x+.5,.22) for x in range(4)],'synth':[(x*.5,.22) for x in range(8)],'club':[(0,.4),(.75,.3),(1.5,.4),(2.25,.3),(3,.4)]}[STY]
for bar in range(int(T/2)):
    b0=bar*2.0;drop=bar>=2 and bar not in(brk,16,17,25);r=roots[bar];mo=A if (bar//2)%2==0 or bar<2 else B
    if not(STY=='trap' and bar in(6,7)):
        for b,w in mo:add(b0+b*bt,V[0](m(up+deg(w))),V[1]*(1 if drop else .65))
    if STY in('synth','house','trap'):add(b0,pad([r+24,r+24+deg(2),r+24+7],2.0),.22 if drop else .34)
    if not drop:add(b0,bass(m(r),1.9),.22)
    if drop:
        if STY in('phonk','house','synth','club'):ks=[0,1,2,3]
        else:ks=[0]+list(fill)
        for b in ks:add(b0+b*bt,kick,.85)
        for b in((1,3) if STY!='trap' else (2,)):add(b0+b*bt,clap,.55)
        if STY=='trap':
            for h in range(16):
                add(b0+h*.125,hat,.3 if h%2==0 else .14)
            if bar%2:
                for h in range(6):add(b0+1.5+h/12,hat,.22)
        else:
            for h in range(8):add(b0+h*.25,hat,.33 if h%2 else .18)
            if STY in('house','club','synth'):
                for h in range(4):add(b0+h*.5+.25,oh,.22)
        for j,(b,d) in enumerate(bp):add(b0+b*bt,bass(m(r),d,(-.5 if STY=='trap' and j==2 and bar%4==3 else 0)),.42)
    elif bar in(1,brk,17,25):
        for h in range(16):add(b0+h*.125,clap,.03+.022*h)
    else:add(b0,kick,.8)
t=tt(1.6);bf=R.uniform(31,37);boom=np.tanh(4*np.sin(2*np.pi*(bf*t+70*.09*(1-np.exp(-t/.09)))))*np.exp(-t/.5)
for b in [x for x in range(4,int(T),4) if x!=32]:add(b,boom,.78)
t=tt(1.9)
for s in [x for x in(2.1,18.1,34.1,50.1) if x<T]:add(s,filt(N(t),3000,'high')*(t/1.9)**2,.25)
t=tt(1.5)
for s in [x for x in(4,20,36,52) if x<T]:add(s,filt(N(t),2500,'high')*np.exp(-t/.4),.35)
x=np.tanh(mix[:n]*1.1);x[-int(.08*sr):]*=np.linspace(1,0,int(.08*sr));x*=.89/abs(x).max()
w=out+'.wav';wavfile.write(w,sr,(np.stack([x,x],1)*32767).astype(np.int16));subprocess.run(['ffmpeg','-v','error','-y','-i',w,'-c:a','aac','-b:a','192k',out],check=True);os.remove(w);print(out,STY,base,prog)
