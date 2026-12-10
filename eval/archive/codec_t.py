import cv2 as cv, numpy as np, glob, time, io
from PIL import Image
from gui.sherloq_app.core import jpeg_codec as J
from gui.sherloq_app.core.encoder import STANDARD_HUFFMAN_BITS as B
print(len(J._AC_LUMA_VALUES), sum(B[(1,0)]), len(J._AC_CHROMA_VALUES), sum(B[(1,1)]))
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
im=cv.resize(cv.imread(sorted(glob.glob(S+'/cam/real/*.jpg'))[3]),(1203,901))
for sub in ('4:2:0','4:4:4'):
    j=J.from_image(im,85,sub); t=time.time(); data=J.write(j); te=time.time()-t
    dec=J.decode(data); print(sub,'write %.2fs'%te, len(data), 'psnr', cv.PSNR(dec,np.ascontiguousarray(im)))
    t=time.time(); j2=J.read(data); print('read %.2fs'%(time.time()-t), all(np.array_equal(a.coef,b.coef) for a,b in zip(j.components,j2.components)))
# read libjpeg-written files incl. restart markers and 4:2:2
for kw in ({'quality':90},{'quality':75,'subsampling':1},{'quality':95,'subsampling':0}):
    b=io.BytesIO(); Image.fromarray(im[:,:,::-1]).save(b,'JPEG',**kw); data=b.getvalue()
    j=J.read(data); out=J.write(j)
    print(kw, np.abs(J.decode(out).astype(int)-J.decode(data)).max())
_,enc=cv.imencode('.jpg',im,[cv.IMWRITE_JPEG_QUALITY,88,cv.IMWRITE_JPEG_RST_INTERVAL,3]); data=enc.tobytes(); j=J.read(data); print('rst', np.abs(J.decode(J.write(j)).astype(int)-J.decode(data)).max())
gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY); _,enc=cv.imencode('.jpg',gray); j=J.read(enc.tobytes()); print('gray',len(j.components), np.abs(cv.imdecode(np.frombuffer(J.write(j),np.uint8),0).astype(int)-cv.imdecode(enc,0)).max())
ok=0;n=0
for f in sorted(glob.glob(S+'/cam/real/*.jpg'))[:40]:
    data=open(f,'rb').read()
    try:
        t=time.time(); j=J.read(data); dt=time.time()-t; out=J.write(j)
        d=np.abs(J.decode(out).astype(int)-J.decode(data).astype(int)).max(); ok+=d==0; n+=1
        if d: print('diff',f.split('/')[-1],d)
    except J.JpegCodecError as e: print('refused',f.split('/')[-1],e)
print('camera exact',ok,n)
