import pickle, json
from pathlib import Path
from gui.sherloq_app.bench import train_stego as T
from gui.sherloq_app.core import stego_ml as M
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
rows=pickle.load(open(S+'/ml/train_rows.pkl','rb'))
for method,name in T.METHODS.items():
    result=T.summary(T.cross_validate(rows,method))
    model=T.fit(rows,method)
    model.meta={"name":name,"features":"colour residual co-occurrence (7 SRM kernels, T=2)","tile":M.TILE,"rates":list(T.RATES),"photos":102,"images":len(rows),**result}
    model.save(Path('gui/models')/M.MODELS[name]); print(name,json.dumps(result),flush=True)
