import sys,time,base64,json,os,hashlib
import affix_edges as Af
import source_role as R
from raw_orbit_pointer import selectmask
def job(docs,cap=None):
 clean=[d.translate(None,b'[]') for d in docs];split=[hashlib.sha256(d).digest()[0]%2 for d in docs]
 for k,train,test in [('cross',[d for d,s in zip(clean,split) if not s],[d for d,s in zip(clean,split) if s]),('full',clean,[])]:
    t=time.perf_counter();rows=Af.baserows(train);D=selectmask(train);aff,_=Af.fit(train,rows,D);X=R.links(train,rows,aff);head,z=R.fit(X,axis_count=cap);v=R.score(X,head)
    p=dict(seconds=time.perf_counter()-t,head=head,diagnostics=z,train_raw_gain=float(v.sum()),affix=aff)
    if test:p['eval_raw_gain']=float(R.score(R.links(test,rows,aff),head).sum())
    print('RESULT '+k+' '+json.dumps(p,separators=(',',':')),flush=True)
if __name__=='__main__':
 job([base64.b64decode(v) for v in json.load(open(os.environ['RAW_TRAIN_JSON']))['docs_base64']])
