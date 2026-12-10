import numpy as np, pickle, cv2 as cv
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
rows=pickle.load(open(S+'/ml/gen_loc_rows.pkl','rb'))
T=128; STEP=64
def gshape(shape): h,w=shape; return (len(range(0,h-T+1,STEP)),len(range(0,w-T+1,STEP)))
def marked(r,k,minc):
    gs=gshape(r['shape']); v=r['v'].reshape(gs)
    med=np.median(v); mad=1.4826*np.median(abs(v-med))+0.02
    m=(v>med+k*mad).astype(np.uint8)
    n,lab,st,_=cv.connectedComponentsWithStats(m,connectivity=4)
    keep=np.zeros_like(m,bool)
    for i in range(1,n):
        if st[i,4]>=minc: keep|=lab==i
    return keep.ravel()
for minc in (3,4,6):
  for k in (2,3,4,5,6):
    out=[]
    for fmt in ('jpg90','png'):
        cl=[r for r in rows if r['fmt']==fmt and r['kind']=='clean']
        fp=np.mean([marked(r,k,minc).any() for r in cl])
        dets=[]
        for g in ('flux','hidream','sd35','sdxl','yosemite'):
            co=[r for r in rows if r['fmt']==fmt and r['gen']==g and r['kind']=='comp']
            hit=[]; 
            for r in co:
                mk=marked(r,k,minc); hit.append(mk.any() and (mk&r['ins']).sum()>=0.5*mk.sum())
            dets.append(np.mean(hit))
        out.append('%s fp %.2f det %s'%(fmt,fp,' '.join('%.2f'%d for d in dets)))
    print(minc,k,' | '.join(out))
