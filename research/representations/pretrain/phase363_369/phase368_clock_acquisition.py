"""Actual full natural source additive clock operation proposal.
Physical completed type registry derived from actual typed schema and
phase/STOP, no occurrence/time ID as a learned feature. Every prior
occurrence stores exact before-birth causal prefix type counts.
"""
import json,hashlib,struct,time,resource,sys
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from nominal_actual_source import acquire
from positional_donor_model import Model as LDP
from learned_causal_clock import Clock,Score,Donor,Model,Catalog
from joint_latent_parse import Limits,Refused
from predictive_state_operations import Work,Refused as WRefused
from portable_predictive_instrument import Limits as ALimits
from phase330_completed_span_panel import dy

def type_id(phase,route,post,final,S):return (((phase*len(S.pre)+route)*len(S.post)+post)*2+int(final))
def type_decode(i,S):
    i,f=divmod(i,2);i,p=divmod(i,len(S.post));j,r=divmod(i,len(S.pre));return dict(phase=j,pre=list(S.pre[r]),post=[list(x)for x in S.post[p]],final=bool(f))

def source(sec):
    O,Y,I,V=acquire(sec);M=json.loads(Path('phase367_positional_old_mass.json').read_text());z=Path('phase367_positional_old_mass.private.bin').read_bytes();old=Path('phase365_positional_source_chart.proposal.private.bin').read_bytes();assert hashlib.sha256(old).hexdigest()==M['old_ldp_sha256']and hashlib.sha256(z).hexdigest()==M['mass_sha256']and O.source.hex()==M['source_token']and M['events']==O.N;L=LDP.read(old);assert L.old==O.old.wire();A=tuple(struct.iter_unpack('<QqQq',z));assert len(A)==O.N;return O,Y,I,V,A,L,old

def events(O,Y,I,V,A):
    K=2*len(O.S.pre)*len(O.S.post)*2;P=[0]*K;history=[];last=None;cache={};n=0
    for e in O.events(Y,I,V):
        ml,el,mh,eh=A[n];B=(dy(ml,el),min(F(1),dy(mh,eh)));R=[[],[]]
        def mass(key):
            if key not in cache:
                ns,values=key;D=Counter()
                for w,z in O.renderer(e.route,0,tuple(zip(ns,values))):
                    if O.allowed(e.route,w):D[w]+=z
                cache[key]=(sum(D.values()),D)
            z,D=cache[key];return z,D.get(e.word,0)
        if last is not None:
            for x,k,j,Q in history:
                z,h=mass(k)
                if not z:continue
                C=tuple((i,a-b)for i,(a,b)in enumerate(zip(P,Q,strict=True))if a!=b);assert sum(v for i,v in C)==n-j;D=Donor(C,z,h);R[1].append(D)
                if last==x:R[0].append(D)
        t=type_id(O.A.next_field,e.route,e.post,bool(e.word[0]),O.S);yield B,tuple(map(tuple,R)),t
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
    t=time.monotonic();O,Y,I,V,A,M,old=source(sec);L=Limits(work,cells,sec,bits=limbs);W=Work(work,cells,sec);P=ALimits(limbs,250000000,250000000,24,W);n=0;T=Counter();reason=None;R=None
    with Catalog(Clock(),Score.from_LDP(M),O.old.rates,L,P,W,24,source_token=O.source.hex(),old_token=hashlib.sha256(old).hexdigest(),owner_certified=True)as C:
        try:
            for B,Q,j in events(O,Y,I,V,A):
                C.add(B,Q);n+=1;T[j]+=1
                if n%10000==0:print('complete',n,'seconds',round(time.monotonic()-t,2),flush=True)
            C.seal(O.N,owner_certified=True);G=C.geometry();X=C.shortlist(lambda clk:Model(old,clk).wire());best=X['best'];o,clk,cp=best if best else(None,None,None)
            if best:assert Model.read(cp).wire()==cp;Path(out+'.proposal.private.bin').write_bytes(cp);R=dict(event_type=o.event_type,type=type_decode(o.event_type,O.S),increment=o.increment,plateau=o.extent,derivative_ticks=o.derivative,terms=o.changed,cp_bytes=len(cp),cp_sha256=hashlib.sha256(cp).hexdigest());
        except(Refused,WRefused,MemoryError,TimeoutError,RecursionError)as e:reason=type(e).__name__+': '+str(e);G=None;X=None
    B=dict(scope='actual whole natural TRAIN additive position clock operation proposal from exact observed interval physical type counts and raw loss derivative, not finite fit; general all-clock relaxed support upper only',complete=n==O.N and reason is None,events=n,expected=O.N,reason=reason,types=[dict(id=i,events=v,**type_decode(i,O.S))for i,v in sorted(T.items())],geometry=G,offers=X['offers']if X else None,best=R,all_clock_raw_upper_bits=X['all_clock_raw_upper']/(1<<24)if X else None,limits=L.receipt(),named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(out+'.json').write_text(json.dumps(B,indent=2));return B
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
