"""Exact observed-source endpoint chart for KEL1. All raw marker
prefixes and byte base inverse factors are already available from
the same authorized FIT. Never use this future liveness in generation.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,Counter
from time import perf_counter
from reward_transducer_search import uv,blob,Refuse
from morphology_raw_prequential import log_ticks
from keyed_observed_effect import writes,reads,apply,key_wire,world_wire,pq
import causal_keyed_writer as K

def signed_log(q,bits):
    q=F(q)
    if q<=0:raise ValueError("positive raw evidence")
    if q>=1:return log_ticks(q,bits)
    a,b=log_ticks(1/q,bits);return -b,-a

@dataclass(frozen=True)
class Read:
    at:int;keys:tuple;residual:bytes;inverse:F
@dataclass(frozen=True)
class Write:
    at:int;rows:tuple
@dataclass(frozen=True)
class Doc:
    events:tuple;last:tuple
class Compiler:
    """Exact all-use source incidence for already learned KWR schemas;
    no new parser/source hypothesis scan. Actual inverse ledger binding
    checked through existing KWR.Source and owner source digests.
    """
    def __init__(self,S,M,C):
        if S.base!=M.base:raise ValueError("same frozen base")
        st=perf_counter();D=[[]for _ in range(len(S.offsets)-1)];a={};b={};count=Counter()
        for d,t,g in S.L:
            C.charge()
            if g not in a:
                C.charge(sum(len(m.writers)for m in M.modules));a[g]=writes(M,S.line_types[g])
            R=a[g]
            if R:D[d].append(Write(t,R));count['write_events']+=len(R)
        for q in S.Q:
            C.charge()
            if q.pattern not in b:
                C.charge(len(M.modules));b[q.pattern]=reads(M,S.query_types[q.pattern])
            keys=b[q.pattern]
            if keys and q.residual:D[q.doc].append(Read(q.at,keys,q.residual,q.inverse));count['read_events']+=1
        self.M=M;self.docs=[];self.stats=count;self.bytes=0
        for A in D:
            A.sort(key=lambda e:(e.at,not isinstance(e,Write)));last={}
            for u in A:
                if isinstance(u,Read):
                    for k in u.keys:last[k]=u.at
            B=[]
            for e in A:
                if isinstance(e,Read):B.append(e)
                else:
                    # Dead writes never affect any subsequent source
                    # queried key, even if all later writes skipped.
                    R=[]
                    for j,W in e.rows:
                        V=tuple((k,v)for k,v in W if last.get(k,-1)>=e.at)
                        if V:R.append((j,V))
                    if R:B.append(Write(e.at,tuple(R)));count['live_write_events']+=len(R)
            T=Doc(tuple(B),tuple(sorted(last.items())));self.docs.append(T)
            for e in B:
                if isinstance(e,Read):self.bytes+=len(uv(e.at))+len(blob(e.residual))+len(pq(e.inverse))+sum(len(key_wire(k))for k in e.keys)
                else:self.bytes+=len(uv(e.at))+sum(len(uv(j))+len(world_wire(W))for j,W in e.rows)
            self.bytes+=sum(len(key_wire(k))+len(uv(t))for k,t in T.last);C.charge(0,sum(count.values())+len(a)+len(b))
        self.seconds=perf_counter()-st;self.bits=S.bits
    def report(self):return dict(self.stats,docs=len(self.docs),named_event_payload=self.bytes,compile_seconds=self.seconds)

def local(M,R,V):
    N=Z=F(1)
    for j,key in R.keys:
        w=V.get((j,key))
        if w is not None:
            b=M.modules[j].rate;Z+=b
            if K.match(w,R.residual):N+=b*R.inverse
    return N,Z
def project(W,last,t,strict=False):
    return tuple((k,v)for k,v in W if (last.get(k,-1)>t if strict else last.get(k,-1)>=t))

def kernel_bound(M,R,P):
    """All possible past values per queried key; allow independent
    optimistic choices 'matching' or 'absent', ignore dynamic coupling.
    N/Z <= inverse, adding matching increases, mismatch decreases."""
    b=F(0)
    for j,key in R.keys:
        if any(K.match(v,R.residual)for v in P.get((j,key),())):b+=M.modules[j].rate
    return (1+b*R.inverse)/(1+b)

class Chart:
    def __init__(self,C,M,*,max_payload=None,max_bits=None):
        self.C=C;self.M=M;self.cap=max_payload;self.limbs=max_bits;self.peak_rows=0;self.peak_payload=0;self.stats=Counter()
    def checkq(self,x):
        if self.limbs is not None and max(x.numerator.bit_length(),x.denominator.bit_length())>self.limbs:raise Refuse("actual latent source coefficient bits")
        return x
    def check(self,A):
        n=len(A);b=len(uv(n))+sum(len(blob(world_wire(W)+pq(p)))for W,p in A.items());self.peak_rows=max(n,self.peak_rows);self.peak_payload=max(b,self.peak_payload);self.C.charge(0,n)
        if self.cap is not None and b>self.cap:raise Refuse("actual latent source state payload")
    def raw(self,D,G):
        if len(G)!=len(self.M.modules)or any(not 0<=q<=1 for q in G):raise ValueError("actual tied gate assignment")
        last=dict(D.last);A={():F(1)}
        for e in D.events:
            if isinstance(e,Read):
                R=defaultdict(F)
                for W,p in A.items():
                    self.C.charge(1+len(e.keys));N,Z=local(self.M,e,dict(W));w=project(W,last,e.at,True);R[w]=self.checkq(R[w]+p*N/Z)
                A=R;self.stats['read_rows']+=len(A)
            else:
                for j,delta in e.rows:
                    q=G[j]
                    if not q:continue
                    R=defaultdict(F)
                    for W,p in A.items():
                        self.C.charge();W0=project(W,last,e.at)
                        if q!=1:R[W0]=self.checkq(R[W0]+p*(1-q))
                        W1=apply(W0,delta);R[W1]=self.checkq(R[W1]+p*q)
                        self.C.charge(0,len(R))
                    A=R;self.check(A);self.stats['write_rows']+=len(A)
            self.check(A)
        return self.checkq(sum(A.values(),F(0)))
    def score(self,D,G,bits):
        a=b=0
        for d in D:
            self.C.charge();p=self.raw(d,G);l,u=signed_log(p,bits);a+=l;b+=u
        return a,b
    def report(self):return dict(self.stats,peak_named_latent_rows=self.peak_rows,peak_named_latent_payload=self.peak_payload)

