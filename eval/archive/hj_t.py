import cv2 as cv, numpy as np, glob, time, tempfile, os
from gui.sherloq_app.core import jpeg_codec as J, hide_jpeg as HJ, stego_jpeg as SJ
from gui.sherloq_app.core.jpeg import file_tables
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
im=cv.resize(cv.imread(sorted(glob.glob(S+'/cam/real/*.jpg'))[3]),(1203,901))
print('cv psnr', cv.PSNR(cv.imdecode(cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,85])[1],1),np.ascontiguousarray(im)))
def detect(data):
    p=os.path.join(S,'t_hj.jpg'); open(p,'wb').write(data)
    t=file_tables(p); r=SJ.analyse(cv.imread(p),t[0],'',SJ.file_luma(p)); return r
base=J.write(J.from_image(im,85)); r=detect(base); print('clean', round(r.jsteg_extent,2), round(r.beta,3), round(r.og_score,2), round(r.error,3))
rng=np.random.default_rng(0)
for m in HJ.METHODS:
    j=J.read(base); cap=HJ.capacity(j,m)
    for share in (0.1,0.5,1.0):
        j=J.read(base); pay=bytes(rng.integers(0,256,max(1,int(cap*share)),dtype=np.uint8))
        try: note=HJ.embed(j,m,pay,'pw')
        except ValueError as e: print(m,share,'ERR',e); continue
        out=J.write(j); back=HJ.extract(J.read(out),m,'pw'); r=detect(out)
        print(m,share,cap,back==pay, HJ.extract(J.read(out),m,'px')==pay if m!='JSteg' else '', 'jsteg %.2f beta %.3f og %.2f'%(r.jsteg_extent,r.beta,r.og_score), note[:70])
