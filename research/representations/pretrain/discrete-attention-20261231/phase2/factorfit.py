"""First pre-registered raw-synthesis test on fresh factorial control. No test access.
Call with output checkpoint path on temporary cloud. Needs factorbench and pinned synthesis."""
import hashlib,json,math,resource,sys,time
from collections import Counter,defaultdict
import factorbench as f
import raw_synthesis as la
def groups(split,n,cap):
    out=[];used=0;j=0
    while True:
        q=f.group(split,j,n);z=sum(len(e.raw) for e in q)
        if used+z>cap:return out
        out.append(q);j+=1;used+=z
def fit_bg(documents):
    rows=defaultdict(Counter)
    for doc in documents:
        h=(256,256)
        for x in doc:
            for c in ((),h[1:],h):rows[c][x]+=1
            h=h[1:]+(x,)
    return {','.join(map(str,k)):{str(a):n for a,n in v.items()} for k,v in rows.items()}
class WB:
    def __init__(self,rows):
        self.rows={tuple(map(int,c.split(','))) if c else ():({int(a):n for a,n in r.items()},sum(r.values()),len(r)) for c,r in rows.items()}
    def ps(self,doc):
        h=(256,256);r,n,d=self.rows[()];out=[]
        for x in doc:
            p=(r.get(x,0)+.5)/(n+128)
            for z in (h[1:],h):
                v=self.rows.get(z)
                if v:
                    rr,nn,kk=v;p=(rr.get(x,0)+kk*p)/(nn+kk)
            out.append(p);h=h[1:]+(x,)
        return out
def run(head,bg,qs):
    cache={}
    def allp(doc):
        if doc not in cache:cache[doc]=la.logprobs(head,doc,bg.ps(doc))
        return cache[doc]
    return f.evaluate(qs,lambda p,y:math.fsum(allp(p+y)[len(p):]),lambda s:math.fsum(allp(s)))
def normsize(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def digest(qs):
    hh=hashlib.sha256()
    for q in qs:
        for e in q:hh.update(len(e.raw).to_bytes(8,'big'));hh.update(e.raw)
    return hh.hexdigest()
def main():
    start=time.perf_counter();cpu=time.process_time();qs=groups('train',2,65536);raw=[e.raw for q in qs for e in q]
    t=time.perf_counter();R=fit_bg(raw);B=WB(R);bgs=[B.ps(doc) for doc in raw];prep=time.perf_counter()-t
    t=time.perf_counter();cp,meta=la.fit(raw,bgs,slots=3,native_tags=1,max_reads=2,max_fronts=1,denominator=4)
    fit=time.perf_counter()-t;ref={'off':True,'weight':0,'denominator':4};t=time.perf_counter();base=run(ref,B,qs);got=run(cp,B,qs);evalt=time.perf_counter()-t
    GO=got['conditional_two_answer_bits']<1 and got['signed_interaction']>0
    # Before opening any development: eliminate floating-point round-off-only "success".
    # Strict empirical <1 and positive interaction is required by prereg, but a tiny positive
    # decimal from cancellation is NOT independently meaningful evidence. Check pair rows
    # if necessary and expose if unresolved. No tolerance used to manufacture improvement.
    dres=None;dsha=None
    if GO:
        dev=groups('development',2,65536);dres=dict(candidate=run(cp,B,dev),base=run(ref,B,dev));dsha=digest(dev)
    payload=normsize(dict(format='factor-raw-joint-v1',WB_order=2,padded_BOS=256,rows=R,relation=cp))
    if len(sys.argv)>1:
        with open(sys.argv[1],'wb') as out:out.write(payload)
    print(json.dumps(dict(training_quartets=len(qs),training_bytes=sum(map(len,raw)),raw_train_digest=digest(qs),fit_meta=meta,trained_head=cp,
       checkpoint_bytes=len(payload),checkpoint_sha=hashlib.sha256(payload).hexdigest(),training_raw_and_contrast={'base':base,'fitted':got},
       gate_result='development opened once' if GO else 'STOP; development and final not opened',development_results=dres,development_digest=dsha,
       final_examined=False,seconds={'fit_and_cache_background':prep,'fit_relational_synthesis':fit,'train_diagnostic':evalt,'all_wall':time.perf_counter()-start,
       'all_cpu':time.process_time()-cpu},peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
if __name__=='__main__':main()
