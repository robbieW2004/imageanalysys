import pickle, collections
S='/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad'
res=pickle.load(open(S+'/ml/real_eval.pkl','rb'))
c=collections.defaultdict(lambda:[0,0])
for i,out in res:
    for version,kind,rate,r,ng in out:
        for name,(score,thr,flag) in r.items():
            k=(version,kind,rate,name); c[k][0]+=flag; c[k][1]+=1
for k in sorted(c): print(k, '%d/%d'%tuple(c[k]))
