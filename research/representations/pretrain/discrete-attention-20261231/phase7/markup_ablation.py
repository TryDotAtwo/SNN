
import time,base64,hashlib,json
from raw_orbit_pointer import selectmask
import affix_edges as A
import typed_writer as T
def ablate(docs,removed):
 xs=[d.translate(None,removed) for d in docs];q=[hashlib.sha256(d).digest()[0]%2 for d in docs]
 out={}
 for name,ds,evald in [('full',xs,[]),('cross',[x for x,h in zip(xs,q) if not h],[x for x,h in zip(xs,q) if h])]:
  t=time.perf_counter();B=A.baserows(ds);D=selectmask(ds);aff,ad=A.fit(ds,B,D)
  head,td=T.train(ds,B,aff)
  st=dict(seconds=time.perf_counter()-t,mask=list(D),training_bytes=sum(map(len,ds)),docs=len(ds),identity_gain=ad['identity_gain'],affix_raw_gain=ad['raw_gain'],affix_nrules=len(aff['layers']),affix_wire=ad['total_wire_bytes'],typed_winner=head,typed_best_by_nkeys=td['best_by_number_declared_keys'])
  if evald:
   ra=A.score(aff,B,evald);st['cross']={'docs':len(evald),'bytes':sum(map(len,evald)),'id_gain':ra[0],'affix_gain':ra[-1],'typed_gain':T.score(head,evald,B,aff)}
  out[name]=st;print('RESULT '+name+' '+json.dumps(st,separators=(',',':')),flush=True)
 return out
if __name__=='__main__':
 import os
 D=[base64.b64decode(x) for x in json.load(open(os.environ['RAW_TRAIN_JSON']))['docs_base64']];ablate(D,b'[]')
