"""Source-only NCL1 neutral continuation support/length/odds proposals.

Uses directed aggregate exposure/complete+strict marks from r1=1, no
raw source read by this module. Actual finite dyadic rate cutoff from
paid raw upper. Weighted neutral opportunity bounds from exact duration
recurrence and public document LENGTH capacities, not guessed segmentation.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from bisect import bisect_right
from functools import lru_cache
from math import prod
from time import perf_counter
from raw_lexical_odds import put
from raw_record_schema import field
from certified_log_accumulation import ln_bounds,log2_bounds
from phase89_smoothing import cpread
import zlib

def ep(x):
    m,e=map(int,x);return F(m)*F(2)**e

def floorlog(q):
    q=F(q)
    if q<=0:raise ValueError('positive ratio')
    k=q.numerator.bit_length()-q.denominator.bit_length()
    return k-(q<F(2)**k)

def dyadic_near(q):
    if q<=0:return ()
    k=floorlog(q);return tuple(F(2)**j for j in sorted(set(max(-63,min(63,i))for i in(k,k+1))))

def minfee(base):return 4+len(put(len(base)))+len(put(1))+1

def body_wire(tickets,den,ids):
    A=tuple(sorted(ids));b=put(len(tickets)-1)+b''.join(put(x)for x in tickets[1:])+put(den)+put(len(A))+b''.join(put(i)+put(u)for i,u in A)
    return min((b'\0'+b,b'\1'+zlib.compress(b,9)),key=lambda x:(len(x),x))

def cp_fee(base,body):return 4+len(put(len(base)))+len(field(body))
def cp_from_body(base,body):return b'NCL1'+field(base)+field(body)

def support_caps(offsets):
    L=sorted(b-a for a,b in zip(offsets,offsets[1:]))
    if not L or L[0]<0 or offsets[0]:raise ValueError('external document lengths')
    M=L[-1];C=[];j=0
    for i in range(M):
        while j<len(L)and L[j]<=i:j+=1
        C.append(len(L)-j)
    return tuple(C)

@dataclass(frozen=True)
class CapacityOrder:
    count:tuple
    value:tuple
    weight:tuple
    @classmethod
    def make(cls,X,reverse=False):
        X=sorted(((F(a),int(n))for a,n in X if n),reverse=reverse);C=[0];V=[F(0)];W=[]
        for a,n in X:
            C.append(C[-1]+n);V.append(V[-1]+a*n);W.append(a)
        return cls(tuple(C),tuple(V),tuple(W))
    def mass(self,x):
        if not 0<=x<=self.count[-1]:raise ValueError('aggregate event mass / capacity')
        i=bisect_right(self.count,x)-1
        if i==len(self.weight):return self.value[-1]
        return self.value[i]+self.weight[i]*(x-self.count[i])

class Opportunities:
    def __init__(self,caps):
        self.caps=tuple(caps);self.N=sum(caps);self.cache={}
        if self.N<=0:raise ValueError('nonempty raw capacities')
        p=[0]
        for n in caps:p.append(p[-1]+n)
        self.cump=tuple(p)
    def envelope(self,l,e):
        k=l,e
        if k in self.cache:return self.cache[k]
        if l<2 or not 0<e<=1:raise ValueError('long length birth')
        # α_i = (1-e)α_{i-1}+e α_{i-l}. Exact future interval from
        # last l values; aggregation of all later offsets safe.
        A=[];n=len(self.caps);stop=n
        for i in range(n):
            a=F(1)if not i else (1-e)*A[-1]+(e*A[i-l]if i>=l else 0)
            A.append(a)
            if i+1>=l and i+1<n:
                lo=min(A[-l:]);hi=max(A[-l:])
                # Numerical workload stop only, not a modeling threshold.
                # For τ≤1 this tail uncertainty <1/3 aggregate mass tick.
                if (hi-lo)*3*self.N<=1:stop=i+1;break
        X=list(zip(A,self.caps[:stop]));Y=X.copy()
        if stop<n:
            tail=self.N-self.cump[stop];X.append((min(A[-l:]),tail));Y.append((max(A[-l:]),tail))
        Q=CapacityOrder.make(X),CapacityOrder.make(Y,True),stop
        self.cache[k]=Q;return Q

def inv_ln2_upper(N):
    m=1
    while True:
        a,b=ln_bounds(2,m)
        if a and (1/a-1/b)*max(1,N)<=F(1,8):return 1/a
        m*=2

@lru_cache(None)
def log2lo(q,p):
    q=F(q);a,b=log2_bounds(q.numerator,p);c,d=log2_bounds(q.denominator,p);return F(a-d,1<<p)

@dataclass(frozen=True)
class Candidate:
    length:int
    rate:F
    boost:F
    ids:tuple
    C:F
    E:F
    raw_lower:F
    paid_lower:F
    body:bytes
    method:str

def pack_candidate(base,l,e,t,ids,C,E,raw,method):
    if e.denominator>=(1<<64)or e.numerator>=1<<64 or t.numerator>=1<<64 or t.denominator>=1<<64:raise ValueError('native uint64 ticket cap')
    L=[0]*(l+1);L[1]=e.denominator-e.numerator;L[l]=e.numerator
    body=body_wire(L,t.denominator,tuple((i,t.numerator)for i in ids));paid=raw-8*cp_fee(base,body)
    return Candidate(l,e,t,tuple(ids),C,E,raw,paid,body,method)

def scan(base,rows,caps,*,deadline=float('inf')):
    """Complete ratio-prefix finite offered grid. For each length, all
    strict positive residual words ordered by lower R/C. Every prefix
    offers dyadic τ near R/E and simple analytic 2R/(3C); all payable
    dyadic e by theorem (with uint64 ABI). Actual compressed CP fee used.
    Report best per length only; absence of positive LOWER is not a
    negative raw search result or global support/odds optimum.
    """
    st=perf_counter();O=Opportunities(caps);N=O.N;L=defaultdict(list);mf=minfee(base);inv=inv_ln2_upper(N);p=(16*N).bit_length()
    for x in rows:
        c0,c1=map(ep,x['observed']);e0,e1=map(ep,x['expected']);l=int(x['length']);i=int(x['id'])
        if not 0<=c0<=c1 or not 0<=e0<=e1 or l<2 or i<0:raise ValueError('directed residual records')
        # Sum for a fixed length subset never exceeds N; clip outward
        # upper on exposure at query, not individual independent sums.
        if c0>e1:L[l].append((i,c0,e1))
    out=[];counts=defaultdict(int);complete=True
    # Shorter length first actual offered set, no target tuning.
    for l,V in sorted(L.items()):
        V.sort(key=lambda x:(-(x[1]-x[2])/x[1],x[0]))
        C=E=F(0);I=[];best=None
        for i,c,e0 in V:
            if perf_counter()>=deadline:complete=False;break
            I.append(i);C+=c;E+=e0;counts['prefixes']+=1
            if C>N:raise ArithmeticError('complete/strict mark capacity')
            E0=min(E,F(N));R=C-E0
            if R<=0:continue
            tset=set(dyadic_near(2*R/(3*C)))
            if E0:tset.update(dyadic_near(R/E0))
            # All dyadic rates e from resource/native width and safe
            # paid upper 2N e T > 8 minfee; no guessed cutoff.
            for t in sorted(tset):
                if 2*N*t<=8*mf:continue
                K=min(63,floorlog(N*t/(4*mf)))
                h=log2lo(1+t,p)
                for k in range(K+1):
                    if perf_counter()>=deadline:complete=False;break
                    e=F(1,1<<k)
                    if 2*N*e*t<=8*mf:continue
                    lo,hi,_=O.envelope(l,e);cw=lo.mass(C);ew=hi.mass(E0)
                    raw=e*(cw*h-t*ew*inv)
                    counts['rates']+=1
                    # No candidate could improve strongest cert if even
                    # mandatory outer fee rules it out. No raw pruning.
                    if best is not None and raw-8*mf<=best.paid_lower:continue
                    # If lower is far negative, a compact singleton is
                    # retained separately by caller; do not hide a raw
                    # rejection. This pass selects actual strongest lower.
                    q=pack_candidate(base,l,e,t,I,C,E0,raw,'weighted_capacity')
                    counts['actual_wires']+=1
                    if best is None or q.paid_lower>best.paid_lower:best=q
                if not complete:break
            if not complete:break
        if best is not None:out.append(best)
        if not complete:break
    out.sort(key=lambda x:-x.paid_lower)
    return out,dict(complete=complete,positive_residual_words=sum(map(len,L.values())),lengths=len(L),counts=dict(counts),alpha_envelopes=len(O.cache),time=perf_counter()-st,scope='ratio-prefix offered dyadic menu; exact directed aggregate lower, not global raw optimum')

def summary(x,base):
    return dict(length=x.length,rate=str(x.rate),boost=str(x.boost),words=len(x.ids),observed_lower=float(x.C),expected_upper=float(x.E),raw_lower_bits=float(x.raw_lower),paid_lower_bits=float(x.paid_lower),fee_bytes=cp_fee(base,x.body),method=x.method)

def actual_main():
    # Parent authorized only aggregate neutral exposure, immutable base
    # checkpoint and source document offsets metadata. No raw or TEST.
    from pathlib import Path
    import json,hashlib,resource
    P=Path('phase100_neutral_exposure_result.json');J=json.loads(P.read_text())
    base=Path('phase96_smoothed_selected.bin').read_bytes();meta=json.loads(Path('phase96_tinystories_train_meta.json').read_text())
    if hashlib.sha256(base).hexdigest()!=J['base_sha']or meta['sha']!=J['source_sha']or meta['offsets'][-1]!=J['stats']['events']:raise ValueError('aggregate provenance')
    _,rows=cpread(base);keys=sorted(rows,key=lambda c:(len(c),c))
    if any(not 0<=x['id']<len(keys)or len(keys[x['id']])!=x['length']for x in J['rows']):raise ValueError('canonical base context IDs')
    caps=support_caps(meta['offsets'])
    # Actual bounded proposal prep. Parent's native full score ~4 s;
    # source-generated menu prep governed by explicit caller deadline.
    import sys
    seconds=float(sys.argv[1]) if len(sys.argv)>1 else float('inf')
    M,S=scan(base,J['rows'],caps,deadline=perf_counter()+seconds)
    from phase100_neutral_lift import read
    out=[]
    for q in M:
        cp=cp_from_body(base,q.body);b,ls,d,w=read(cp)
        assert b==base and d==q.boost.denominator and len(w)==len(q.ids)
        name=f'phase100_lift_birth_l{q.length}.bin';Path(name).write_bytes(cp)
        out.append(summary(q,base)|dict(checkpoint=name,sha256=hashlib.sha256(cp).hexdigest()))
    Z=dict(source_sha=J['source_sha'],base_sha=J['base_sha'],solver=S,candidates=out,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path('phase100_lift_birth_result.json').write_text(json.dumps(Z,indent=2));print(json.dumps(Z,indent=2))
if __name__=='__main__':actual_main()
