import numpy as np
from scipy.io import wavfile
from scipy.signal import butter,lfilter
sr=44100;T=32.0;n=int(sr*T);rng=np.random.default_rng(33)
mix=np.zeros(n+sr);bt=.5
def add(t,s,g=1):
    i=int(t*sr);e=min(len(mix),i+len(s));mix[i:e]+=g*s[:e-i]
def tt(d):return np.arange(int(d*sr))/sr
def filt(x,f,k):b,a=butter(2,f,k,fs=sr);return lfilter(b,a,x)
t=tt(.35);kick=np.tanh(3*np.sin(2*np.pi*(48*t+110*.035*(1-np.exp(-t/.035))))*np.exp(-t/.13))
t=tt(.22);clap=filt(rng.standard_normal(len(t)),[900,5000],'band')*np.exp(-t/.06)*1.3
t=tt(.06);hat=filt(rng.standard_normal(len(t)),7500,'high')*np.exp(-t/.015)
def bass(f,d):
    t=tt(d);return np.tanh(2.6*np.sin(2*np.pi*f*t))*np.minimum(1,(d-t)/.03)*np.minimum(1,t/.005)
def bell(f,d=.3):
    t=tt(d);s=np.sign(np.sin(2*np.pi*f*t))+np.sign(np.sin(2*np.pi*f*1.48*t));return filt(s,[400,4500],'band')*np.exp(-t/.09)
m=lambda k:440*2**((k-69)/12)
mel=[(0,76),(1,74),(1.5,71),(2,76),(2.25,76),(3,79),(3.5,74)]
roots=[28,31,26,28]*4
for bar in range(16):
    b0=bar*2.0;drop=bar>=2 and bar!=9
    for b,k in mel: add(b0+b*bt,bell(m(k)),.32 if drop else .2)
    if not drop: add(b0,bass(m(roots[bar]),1.9),.22)
    if drop:
        for b in (0,1,2,3): add(b0+b*bt,kick,.85)
        for b in (1,3): add(b0+b*bt,clap,.5)
        for h in range(8): add(b0+h*.25+(.0),hat,.35 if h%2 else .2)
        for b,d in ((0,.7),(1.5,.45),(2.5,.7)): add(b0+b*bt,bass(m(roots[bar]),d),.42)
    elif bar in(1,9):
        for h in range(16): add(b0+h*.125,clap,.03+.022*h)
    else: add(b0,kick,.8)
t=tt(1.6);boom=np.tanh(4*np.sin(2*np.pi*(34*t+70*.09*(1-np.exp(-t/.09)))))*np.exp(-t/.5)
for b in(4,8,12,16,20,24,28):add(b,boom,.75)
t=tt(1.9);add(18.1,filt(rng.standard_normal(len(t)),3000,'high')*(t/1.9)**2,.25);add(2.1,filt(rng.standard_normal(len(t)),3000,'high')*(t/1.9)**2,.25)
t=tt(1.5);add(4,filt(rng.standard_normal(len(t)),2500,'high')*np.exp(-t/.4),.4)
x=np.tanh(mix[:n]*1.1);x[-int(.08*sr):]*=np.linspace(1,0,int(.08*sr));x*=.89/abs(x).max()
wavfile.write('bikes.wav',sr,(np.stack([x,x],1)*32767).astype(np.int16))
