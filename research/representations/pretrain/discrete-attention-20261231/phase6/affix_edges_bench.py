from affix_edges import *
import os

import hashlib,time,base64,json
from lexical_edges import closed
D=[base64.b64decode(s) for s in json.load(open(os.environ['RAW_TRAIN_JSON']))['docs_base64']]
def ledger(ds,ms):
 g=h=c=0;seen_pairs=set()
 for raw in ds:
    lk=Handles(ms)
    for _,w in closed(raw,ms['mask']):
       for u,v,j in lk.close(w):
          g+=1;seen_pairs.add((u,v))
    h+=bool(lk.prior)
 return dict(alias_edges=g,alias_distinct_ordered_pairs=len(seen_pairs),docs=h)
for key,train,evald in [('full',D,[]),('cross', [d for d in D if hashlib.sha256(d).digest()[0]%2==0],[d for d in D if hashlib.sha256(d).digest()[0]%2])]:
 t=time.perf_counter();rows=baserows(train)
 from raw_orbit_pointer import selectmask
 mask=selectmask(train);m,diag=fit(train,rows,mask)
 ntest=len(evald);out=dict(train=len(train),test=ntest,mask=list(mask),seconds=time.perf_counter()-t,model=m,diag=diag,train_edges=ledger(train,m))
 if evald:out['test_gain_curve']=score(m,rows,evald);out['test_edges']=ledger(evald,m)
 print('RESULT '+key+' '+json.dumps(out,separators=(',',':')),flush=True)
