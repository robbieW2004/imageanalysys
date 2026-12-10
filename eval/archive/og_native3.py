import glob, numpy as np, cv2 as cv
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from gui.sherloq_app.core import stego_jpeg as SJ
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
def one(f):
    try:
        t=np.array(Image.open(f).quantization[0]).reshape(8,8)
        r=SJ.analyse(cv.imread(f), t, y=SJ.file_luma(f))
        return f.split("/")[-1][:24], r.og_measurable, r.og_score, r.error, r.reliable, r.og_slope, r.error_off
    except Exception: return None
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex: rows=[r for r in ex.map(one, sorted(glob.glob(S+'/cam/real/*.jpg'))) if r]
    m=[r for r in rows if r[1]]
    print(len(rows),'measurable',len(m),'flag',[(r[0],round(r[2],2)) for r in m if r[2]>=SJ.OG_FLAG])
    R=np.array([r[2:] for r in rows],float)
    print('reliable',R[:,2].sum(),'err<=.15',(R[:,1]<=.15).sum(),'slope ok',(R[:,3]>=SJ.OG_MIN_SLOPE).sum(), 'slope&err',((R[:,3]>=SJ.OG_MIN_SLOPE)&(R[:,1]<=.15)).sum())
    k=(R[:,3]>=SJ.OG_MIN_SLOPE)&(R[:,1]<=.15); print('flag among slope&err',(R[k,0]>=SJ.OG_FLAG).sum(), 'err/off median', np.median(R[:,1]/R[:,4]))
