import glob, os, sys, time
from gui.sherloq_app.core import stego_text as T
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
files=[f for f in glob.glob(S+'/**/*', recursive=True) if f.lower().endswith(('.jpg','.jpeg','.png','.webp','.gif','.tif','.tiff','.heic','.bmp')) and os.path.getsize(f)<60e6]
n=0; nf=0; nb=0; t0=time.time(); fields=0
for f in files:
    try: r=T.check_file(f)
    except Exception as e: print('ERR',f,e); continue
    n+=1; fields+=len(r.fields)
    if r.hidden: nf+=1; print('FLAG',f.replace(S,''),r.summary_lines()[:3])
    if r.benign: nb+=1
print('files',n,'fields',fields,'flagged',nf,'benign notes',nb,'time %.1f'%(time.time()-t0))
