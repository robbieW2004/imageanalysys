import sys, glob, io, numpy as np, cv2 as cv
from PIL import Image
sys.path.insert(0,'/home/user/imageanalysys')
from gui.sherloq_app.core import stego_jpeg as SJ
from gui.sherloq_app.core.jpeg import file_tables
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
ZZ=None
def idct_blocks(coef, table, shape):
    d=(coef*table[None]).astype(np.float32)
    flat=np.ascontiguousarray(d.reshape(-1,8))
    rows=cv.idct(flat,flags=cv.DCT_ROWS).reshape(-1,8,8)
    cols=cv.idct(np.ascontiguousarray(rows.transpose(0,2,1).reshape(-1,8)),flags=cv.DCT_ROWS).reshape(-1,8,8).transpose(0,2,1)
    bh,bw=shape[0]//8, shape[1]//8
    return cols.reshape(bh,bw,8,8).transpose(0,2,1,3).reshape(bh*8,bw*8)+128
def decode(coef,table,shape): return np.clip(np.rint(idct_blocks(coef,table,shape)),0,255)
def blockiness(p):
    p=p.astype(np.float32)
    r=np.abs(p[7:-1:8,:]-p[8::8,:]).sum(); c=np.abs(p[:,7:-1:8]-p[:,8::8]).sum()
    return (r+c)/(p[7:-1:8,:].size+p[:,7:-1:8].size)
def outguess(coef, rate, rng):
    c=coef.copy().reshape(-1)
    isac=(np.arange(c.size)%64)!=0
    usable=np.flatnonzero(isac&(c!=0)&(c!=1))
    n=int(rate*len(usable)/2)
    pos=rng.permutation(usable)
    emb, spare = pos[:n], pos[n:]
    flat=c
    bits=rng.integers(0,2,n)
    v=flat[emb]; a=np.abs(v); s=np.sign(v)
    newa=(a&~1)|bits
    changed=newa!=a
    # record pair transitions per signed value
    from collections import Counter
    trans=Counter()
    for old,new,sg in zip(a[changed],newa[changed],s[changed]): trans[(int(sg),int(old),int(new))]+=1
    flat[emb]=s*newa
    # corrections: for each (sign, pair) restore counts using spare coefficients
    spare_vals=flat[spare]
    for (sg,old,new),cnt in trans.items():
        pass
    net=Counter()
    for (sg,old,new),cnt in trans.items(): net[(sg,old)]-=cnt; net[(sg,new)]+=cnt
    used=np.zeros(len(spare),bool)
    for (sg,val),d in list(net.items()):
        if d<=0: continue
        partner=val^1
        cand=np.flatnonzero((~used)&(spare_vals==sg*val))
        k=min(d,len(cand)); pick=rng.choice(cand,k,replace=False) if k else []
        spare_vals[pick]=sg*partner; used[pick]=True
    flat[spare]=spare_vals
    return c.reshape(coef.shape)
def attack(y, table, rng_seed=1):
    h,w=y.shape[0]//8*8, y.shape[1]//8*8
    y=y[:h,:w]
    coef,_=SJ.coefficients(y,table)
    BS=blockiness(y)
    BS1=blockiness(decode(outguess(coef,1.0,np.random.default_rng(rng_seed)),table,y.shape))
    yc=y[4:,4:]; hc,wc=yc.shape[0]//8*8, yc.shape[1]//8*8; yc=yc[:hc,:wc]
    cc,_=SJ.coefficients(yc,table)
    pc=decode(cc,table,yc.shape)
    BC=blockiness(pc)
    BC1=blockiness(decode(outguess(cc,1.0,np.random.default_rng(rng_seed)),table,yc.shape))
    return BS,BS1,BC,BC1
def write(gray_pixels, table, q=None):
    b=io.BytesIO()
    Image.fromarray(gray_pixels.astype(np.uint8),'L').save(b,'JPEG',qtables=[[int(x) for x in table.ravel()]] if q is None else None, quality=q if q else 75)
    return b.getvalue()
if __name__=='__main__':
  rows=[]
  files=sorted(glob.glob(S+'/cam/real/*.jpg'))[: int(sys.argv[1]) if len(sys.argv)>1 else 20]
  for f in files:
      im=cv.imread(f,0)
      im=cv.resize(im,(512,int(512*im.shape[0]/im.shape[1])//8*8),interpolation=cv.INTER_AREA)
      cover=write(im,None,q=75)
      from PIL import Image as I
      table=np.array(I.open(io.BytesIO(cover)).quantization[0]).reshape(8,8)
      # PIL quantization is in natural order? check recovery error
      y=cv.imdecode(np.frombuffer(cover,np.uint8),0).astype(np.float32)
      coef,err=SJ.coefficients(y,table)
      out=[]
      for rate in (0,0.25,0.5,1.0):
          if rate==0: data=cover
          else:
              st=outguess(coef,rate,np.random.default_rng(7))
              data=write(decode(st,table,y.shape),table)
          ys=cv.imdecode(np.frombuffer(data,np.uint8),0).astype(np.float32)
          BS,BS1,BC,BC1=attack(ys,table)
          out.append((rate,BS,BS1,BC,BC1))
      rows.append(out)
      print(f.split('/')[-1][:20], round(err,3), ' '.join(f"r{r}: p1={(BS-BC)/(BC1-BC):.2f} p2={((BC1-BC)-(BS1-BS))/(BC1-BC):.2f}" for r,BS,BS1,BC,BC1 in out))
