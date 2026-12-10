import cv2 as cv, numpy as np, glob, os, json, time
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import jpeg_codec as J, hide_jpeg as HJ, stego_jpeg as SJ
from gui.sherloq_app.core.jpeg import file_tables
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
SHARES=(0.05,0.1,0.25,0.5,1.0)
def detect(data,tag):
    p=os.path.join(S,f'ev_{os.getpid()}_{tag}.jpg'); open(p,'wb').write(data)
    try:
        ex=SJ.file_coefficients(p); r=SJ.analyse(cv.imread(p),file_tables(p)[0],'',SJ.file_luma(p),ex[0] if ex else None)
    finally: os.remove(p)
    return dict(js=r.jsteg_extent>=0.05, f5=r.beta>=SJ.BETA_FLAG, og=bool(r.og_measurable and r.og_score>=SJ.OG_FLAG), ogm=bool(r.og_measurable), exact=ex is not None, beta=r.beta, og_score=r.og_score, ext=r.jsteg_extent)
def one(f):
    try:
        r=_one(f)
    except Exception as e:
        import traceback; return ('ERR '+os.path.basename(f), traceback.format_exc()[-300:])
    if r: open(S+'/hj_eval.jsonl','a').write(json.dumps(r)+'\n')
    return r
def _one(f):
    data=open(f,'rb').read()
    try: j0=J.read(data)
    except J.JpegCodecError as e: return None
    rng=np.random.default_rng(len(data)); out={'clean':detect(data,'c')}
    for m in HJ.METHODS:
        cap=HJ.capacity(j0,m)
        for sh in SHARES:
            j=J.read(data); pay=bytes(rng.integers(0,256,max(1,int(cap*sh)),dtype=np.uint8))
            try: HJ.embed(j,m,pay,'pw')
            except ValueError: out[f'{m}_{sh}']=None; continue
            o=J.write(j); d=detect(o,m)
            d['read']=HJ.extract(J.read(o),m,'pw')==pay
            out[f'{m}_{sh}']=d
    return os.path.basename(f), out
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))[::4][:26]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    for r in R:
        if r[0].startswith('ERR'): print(r)
    R=[r for r in R if not r[0].startswith('ERR')]
    json.dump(R,open(S+'/hj_eval.json','w'))
    print('files',len(R))
    c=[o['clean'] for _,o in R]; print('clean js %d f5 %d og %d (og measurable %d)'%(sum(x['js'] for x in c),sum(x['f5'] for x in c),sum(x['og'] for x in c),sum(x['ogm'] for x in c)))
    for m,key in (('JSteg','js'),('F5','f5'),('OutGuess','og')):
        for sh in SHARES:
            v=[o[f'{m}_{sh}'] for _,o in R if o.get(f'{m}_{sh}')]
            print(m,sh,'n',len(v),'read',sum(x['read'] for x in v),'flagged',sum(x[key] for x in v),'measurable',sum(x['ogm'] for x in v))
