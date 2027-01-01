"""Same actual complete source clock derivative via shared integer residuals.
No increased wall/cell/work cap versus incomplete Phase368. All actual
prior occurrence rows, one row with true rooted/detached mask.
"""
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import json,hashlib,time,resource,sys
from phase368_clock_acquisition import source,type_id,type_decode
from phase330_completed_span_panel import dy
from learned_causal_clock import Clock,Score,Model
from learned_causal_clock_fast import FastCatalog,point
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WRefused
from portable_predictive_instrument import Limits as ALimits

def events_fast(O,Y,I,V,A):
    K=2*len(O.S.pre)*len(O.S.post)*2;P=[0]*K;history=[];last=None;cache={};n=0
    for e in O.events(Y,I,V):
        ml,el,mh,eh=A[n];B=(dy(ml,el),min(F(1),dy(mh,eh)));R=[]
        if last is not None:
            for x,k,j,Q in history:
                if k not in cache:
                    ns,values=k;D=Counter()
                    for w,z in O.renderer(e.route,0,tuple(zip(ns,values))):
                        if O.allowed(e.route,w):D[w]+=z
                    cache[k]=(sum(D.values()),D)
                z,D=cache[k]
                if z:R.append((n-j,z,D.get(e.word,0),Q,3 if x==last else 2))
        t=type_id(O.A.next_field,e.route,e.post,bool(e.word[0]),O.S);yield B,tuple(P),tuple(R),t
        x,y=O.S.post[e.post];key=(y,e.values[len(x):])if y else None
        if key is not None:
            if last is not None:history.append((last,key,n,tuple(P)))
            last=key
        P[t]+=1
        if e.word[0]:cache.clear()
        if e.reset:P=[0]*K;history.clear();last=None
        n+=1
    assert n==O.N

def main(sec,cells,work,limbs,out):
    t=time.monotonic();O,Y,I,V,A,M,old=source(sec);L=Limits(work,cells,sec,bits=limbs);W=Work(work,cells,sec);P=ALimits(limbs,250000000,250000000,24,W);n=0;T=Counter();reason=None;R=None;G=X=None;types=tuple(range(2*len(O.S.pre)*len(O.S.post)*2));score=Score.from_LDP(M)
    with FastCatalog(Clock(),score,O.old.rates,L,P,W,24,types=types,source_token=O.source.hex(),old_token=hashlib.sha256(old).hexdigest(),owner_certified=True,distinct_interval_classes=True,compute_upper=False)as C:
        try:
            for B,Q,I0,j in events_fast(O,Y,I,V,A):
                C.add_intervals(B,Q,I0,owner_certified=True);n+=1;T[j]+=1
                if n%10000==0:print('complete',n,'seconds',round(time.monotonic()-t,2),flush=True)
            C.seal(O.N,owner_certified=True);G=C.geometry();X=C.shortlist(lambda clk:Model(old,clk).wire());best=X['best']
            if best:
                o,clk,cp=best;assert Model.read(cp).wire()==cp;R=dict(event_type=o.event_type,type=type_decode(o.event_type,O.S),increment=o.increment,plateau=o.extent,derivative_ticks=o.derivative,terms=o.changed,cp_bytes=len(cp),cp_sha256=hashlib.sha256(cp).hexdigest());
                if o.derivative[0]>0:Path(out+'.proposal.private.bin').write_bytes(cp)
        except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e);G=None;X=None
    B=dict(scope='same actual whole natural TRAIN additive position clock proposal, exact combined integer residuals from actual intervals and membership masks, no all-clock bound or finite point',complete=n==O.N and reason is None,events=n,expected=O.N,reason=reason,types=[dict(id=i,events=v,**type_decode(i,O.S))for i,v in sorted(T.items())],geometry=G,offers=X['offers']if X else None,best=R,limits=L.receipt(),named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
