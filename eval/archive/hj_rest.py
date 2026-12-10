import json, sys
sys.path.insert(0, '/tmp/claude-0/-home-user-imageanalysys/e7893218-2e0c-5dcc-94d6-ed531227a839/scratchpad')
import hj_eval as E
from concurrent.futures import ProcessPoolExecutor
if __name__=='__main__':
    S=E.S; names=sys.argv[1:]
    with ProcessPoolExecutor(4) as ex: R=[r for r in ex.map(E.one,[S+'/cam/real/'+n for n in names]) if r]
    for r in R: print(r[0] if not r[0].startswith('ERR') else r)
