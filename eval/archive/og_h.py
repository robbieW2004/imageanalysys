import numpy as np, sys
sys.path.insert(0,'tests')
from test_stego import _gray_jpeg
from gui.sherloq_app.core import stego_jpeg as SJ
from gui.sherloq_app.core.jpeg import get_tables
t=get_tables(75)[:,:,0]; im=_gray_jpeg(); coef,_=SJ.coefficients(im.astype(np.float32),t)
print(coef.dtype)
st=SJ.outguess_embed(coef,1.0,np.random.default_rng(5))
a0=coef.reshape(-1,64)[:,1:].ravel(); a1=st.reshape(-1,64)[:,1:].ravel()
for v in range(-5,6): print(v,(a0==v).sum(),(a1==v).sum())
