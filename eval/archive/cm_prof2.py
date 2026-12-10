import numpy as np, time
from concurrent.futures import ThreadPoolExecutor
n=1_000_000; c=12
Ff=np.random.rand(n,c).astype(np.float32); idx=np.random.default_rng(0).integers(0,n,n)
pool=ThreadPoolExecutor(4)
def part(a,b):
    d=np.take(Ff,idx[a:b],axis=0); d-=Ff[a:b]; return np.einsum("ij,ij->i",d,d)
t=time.time(); e=part(0,n); print("single",time.time()-t)
cuts=np.linspace(0,n,5).astype(int)
t=time.time(); e=np.concatenate(list(pool.map(lambda k: part(cuts[k],cuts[k+1]),range(4)))); print("threads",time.time()-t)
cuts=np.linspace(0,n,17).astype(int)
t=time.time(); e=np.concatenate(list(pool.map(lambda k: part(cuts[k],cuts[k+1]),range(16)))); print("threads16",time.time()-t)
