import sys, glob, io, numpy as np, cv2 as cv
from PIL import Image
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'; sys.path.insert(0,S)
from og_proto import outguess, decode, blockiness, write
from gui.sherloq_app.core import stego_jpeg as SJ
for name in ['Nikon_D60','Canon_EOS_100D','Apple_iPhone_5','Samsung_GT-I9300']:
    f=glob.glob(S+'/cam/real/'+name+'*.jpg')[0]
    im=cv.imread(f,0); im=cv.resize(im,(512,int(512*im.shape[0]/im.shape[1])//8*8),interpolation=cv.INTER_AREA)
    cover=write(im,None,q=75); table=np.array(Image.open(io.BytesIO(cover)).quantization[0]).reshape(8,8)
    y=cv.imdecode(np.frombuffer(cover,np.uint8),0).astype(np.float32)
    coef,_=SJ.coefficients(y,table)
    yc=y[4:,4:]; yc=yc[:yc.shape[0]//8*8,:yc.shape[1]//8*8]; cc,_=SJ.coefficients(yc,table)
    BS=blockiness(y); BSd=blockiness(decode(coef,table,y.shape)); BC=blockiness(decode(cc,table,yc.shape))
    BC1=blockiness(decode(outguess(cc,1.0,np.random.default_rng(1)),table,yc.shape))
    BS1=blockiness(decode(outguess(coef,1.0,np.random.default_rng(1)),table,y.shape))
    ac=coef.reshape(-1,64)[:,1:]; usable=np.count_nonzero((ac!=0)&(ac!=1))
    print(name, y.shape, 'BS %.3f BSd %.3f BC %.3f BC1 %.3f BS1 %.3f usable %d flat %.2f'%(BS,BSd,BC,BC1,BS1,usable, (np.abs(ac).sum(1)==0).mean()))
