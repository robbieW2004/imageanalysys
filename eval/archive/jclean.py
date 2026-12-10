import cv2 as cv, numpy as np, glob, os
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import stego_jpeg as SJ
from gui.sherloq_app.core.jpeg import file_tables
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    try:
        t=file_tables(f); ex=SJ.file_coefficients(f)
        if not t or 0 not in t: return None
        r=SJ.analyse(cv.imread(f),t[0],'',SJ.file_luma(f),ex[0] if ex else None)
        return os.path.basename(f), ex is not None, r.jsteg_extent>=0.05, r.beta>=SJ.BETA_FLAG, bool(r.og_measurable and r.og_score>=SJ.OG_FLAG), round(r.beta,3), round(r.og_score,2)
    except Exception as e: return os.path.basename(f), 'ERR', str(e)[:100]
if __name__=='__main__':
    fs=sorted(glob.glob(S+'/cam/real/*.jpg'))
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(one,fs) if r]
    for r in R:
        if r[1]=='ERR' or any(r[2:5]): print(r)
    ok=[r for r in R if r[1]!='ERR']
    print('files',len(ok),'exact',sum(r[1] for r in ok),'js',sum(r[2] for r in ok),'f5',sum(r[3] for r in ok),'og',sum(r[4] for r in ok))
