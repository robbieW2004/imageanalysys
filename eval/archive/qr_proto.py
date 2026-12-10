import cv2 as cv, numpy as np, glob, time
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
enc=cv.QRCodeEncoder.create()
def qr(text, module):
    q=enc.encode(text)  # 0/255 with quiet zone?
    return cv.resize(q,None,fx=module,fy=module,interpolation=cv.INTER_NEAREST)
q=qr('flag{hidden in lsb}',3); print('qr',q.shape,q.dtype,np.unique(q))
det=cv.QRCodeDetector(); aru=cv.QRCodeDetectorAruco()
bd=cv.barcode.BarcodeDetector()
f=sorted(glob.glob(S+'/cam/real/*.jpg'))[5]; im=cv.imread(f); im=cv.resize(im,(1600,1200))
st=im.copy(); y,x=300,500; h,w=q.shape
st[y:y+h,x:x+w,2]=(st[y:y+h,x:x+w,2]&0xFE)|(q>0)
plane=((st[:,:,2]&1)*255).astype(np.uint8)
for name,d in (('det',det),('aruco',aru)):
    t=time.time(); ok,txt,pts,_=d.detectAndDecodeMulti(plane); print(name,ok,txt,round(time.time()-t,3))
# low contrast: add +-2 in luminance
lc=im.astype(np.int16); lc[y:y+h,x:x+w]+= np.where(q>0,2,-2)[:,:,None]; lc=np.clip(lc,0,255).astype(np.uint8)
g=cv.cvtColor(lc,cv.COLOR_BGR2GRAY).astype(np.float32)
res=g-cv.medianBlur(g.astype(np.uint8),9).astype(np.float32)
res=cv.GaussianBlur(res,(0,0),1)
b=(res>0).astype(np.uint8)*255
for name,d in (('det',det),('aruco',aru)):
    t=time.time(); ok,txt,pts,_=d.detectAndDecodeMulti(b); print('lowc',name,ok,txt,round(time.time()-t,3))
t=time.time(); ok,txt,pts,_=det.detectAndDecodeMulti(cv.cvtColor(im,cv.COLOR_BGR2GRAY)); print('clean gray',ok,txt,round(time.time()-t,3))
