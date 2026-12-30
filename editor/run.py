"""Runs jobs/current.json. mode "sheet": stills of each clip. mode "edit": see editor/edit.py. mode "track": see editor/track.py."""
import json,os,subprocess,sys,traceback
jobs=json.load(open('jobs/current.json'));jobs=jobs if isinstance(jobs,list) else [jobs];os.makedirs('out',exist_ok=True);os.makedirs('/tmp/clips',exist_ok=True);log=[]
UA='Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0 Safari/537.36'
def get(i,url=None):
    p=f'/tmp/clips/{i}.mp4'
    for u in ([url] if url else [])+[f'https://www.pexels.com/download/video/{i}/']:
        r=subprocess.run(['curl','-sSL','--fail','-m','300','-A',UA,'-o',p,'-w','%{http_code} %{size_download}',u],capture_output=True,text=True)
        log.append(f'{i} {u} -> {r.stdout} {r.stderr.strip()[:150]}')
        if r.returncode==0 and os.path.getsize(p)>200000:return p
def main(job):
    if job['mode']=='songs':
        sys.path.insert(0,'editor');import edit
        for g in job['songs']:
            try:edit.song(g,None,128,log)
            except Exception as x:log.append(f"song {g['name']}: {x!r}")
        return
    ok={}
    for c in job['clips']:
        p=get(c['id'],c.get('url'))
        if p:ok[str(c['id'])]=p
    if job['mode']=='sheet':
        for i,p in ok.items():
            q=subprocess.run(['ffprobe','-v','error','-show_entries','stream=codec_type,width,height,r_frame_rate,duration','-of','compact',p],capture_output=True,text=True).stdout
            log.append(f'{i}: {q.strip()}')
            d=float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
            subprocess.run(['ffmpeg','-v','error','-y','-i',p,'-vf',f'fps={min(2,24/d)},scale=180:320:force_original_aspect_ratio=decrease,pad=180:320,drawgrid=w=45:h=80:color=white@0.25,tile=12x2','-frames:v','1','-q:v','4',f'out/sheet-{i}.jpg'])
    elif job['mode']=='track':
        sys.path.insert(0,'editor');import track;track.run(ok,log)
    else:
        sys.path.insert(0,'editor');import edit;edit.make(job,ok,log)
one=len(sys.argv)>1 and sys.argv[1]!='all'
if one:jobs=[jobs[int(sys.argv[1])]]
bad=False
for j in jobs:
    try:main(j)
    except Exception:log.append(traceback.format_exc());bad=True
open(f"out/log{'-'+sys.argv[1] if one else ''}.txt",'w').write('\n'.join(log));print('\n'.join(log))
sys.exit(1 if bad else 0)
