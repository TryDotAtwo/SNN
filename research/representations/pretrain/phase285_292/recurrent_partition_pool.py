"""Shared exact source quotient for recurrent operation/readout banks.

A deterministic observed signature's proper unrestricted head objective
depends on its complete equality partition of actual source frames,
NOT on physical count values, anonymous operation IDs or signature
bytes. Canonical restricted-growth class numbering shares all directed
sufficient moments and Jensen rate proposals across operation edits.
Selected missing signatures explicitly retain old law. This is raw
objective equivalence only: the actual physical model and head row
keys must be encoded/repriced independently for EACH candidate.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from math import ceil
from types import MappingProxyType
from recurrent_answer_trace import TraceResult
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused,ticks
from pst_exposure_upper import Stats,mixture_upper

REFUSALS=(Refused,WorkRefused,MemoryError,RecursionError)


def partition(signatures,*,missing_neutral=False):
    """Canonical exact source class IDs; -1 is fixed old fallback,
    not a learnable class. Missing count can be an ordinary coordinate
    for full-vector free upper, because any subset may omit it.
    """
    D={};A=[]
    for s in signatures:
        s=tuple(s)
        if missing_neutral and any(v is None for v in s):A.append(-1)
        else:A.append(D.setdefault(s,len(D)))
    return tuple(A)


def refine(A,B,*,active=True):
    """Meet two actual complete equality partitions; shared -1
    inactive mask preserved for deployed selected-feature coarsening.
    Full free-upper partitions must use missing_neutral=False before
    refinement (None is then ordinary observational coordinate).
    """
    if len(A)!=len(B):raise ValueError('same actual complete source partition')
    D={};C=[]
    for a,b in zip(A,B):
        C.append(-1 if active and(a<0 or b<0)else D.setdefault((a,b),len(D)))
    return tuple(C)


@dataclass(frozen=True)
class Bound:
    partition:tuple
    upper:int
    rows:tuple # actual relaxed proper row proposal by canonical class
    classes:int
    active:int


class Pool:
    """All-use source grouping owner. Source/old law/answers/order/
    directed grid immutable; no cross-corpus or cross-old-law reuse.
    Named cache refusal keeps exact direct grouped arithmetic; no
    uncomputed bound is returned as a negative result.
    """
    def __init__(self,T,answers,Y,By,bits,L,W,source_token,old_token):
        if not T.sealed or T.source_token!=source_token or source_token is None or old_token is None or type(bits)is not int or bits<1:raise ValueError('actual complete fixed source and old probability identity')
        self.T=T;self.answers=tuple(answers);I={y:i for i,y in enumerate(self.answers)};self.Y=tuple(I[y]for y in Y);self.By=tuple(tuple(map(F,p))for p in By);self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.N=len(self.Y);self.A=Arena(L);self.cache={};self.stats=Counter()
        if len(I)!=len(self.answers)or self.N!=len(T.frames)or len(self.By)!=self.N or any(len(p)!=2 or not 0<p[0]<=p[1]<=1 for p in self.By):raise ValueError('actual complete aligned answer source')
        try:
            self.A.add(3*self.N);self.inv=tuple(ceil(F(self.S,p[0]))for p in self.By);self.raw_ceiling=sum(ticks(1/p[0],bits)[1]for p in self.By)
        except BaseException:self.A.close();raise
    def close(self):self.cache.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()

    def _bind(self,R):
        if not isinstance(R,TraceResult)or R.owner.T is not self.T or len(R.rows)!=self.N or any(len(s)!=len(R.reads)for s in R.rows):raise ValueError('actual complete same source terminal count chart')

    def bind_chart(self,C):
        self._bind(C.R)
        if C.answers!=self.answers or C.Y!=self.Y or C.By!=self.By or C.bits!=self.bits or C.source_token!=self.source_token or C.old_token!=self.old_token or C.N!=self.N:raise ValueError('actual same source/old law/answer/grid for grouped reuse')

    def bound(self,P):
        P=tuple(P)
        if len(P)!=self.N:raise ValueError('actual complete source partition extent')
        q=self.cache.get(P)
        if q is not None:self.stats['hits']+=1;return q
        H=Arena(self.L);D={};U=0;A=[];n=0
        try:
            for k,y,j in zip(P,self.Y,self.inv):
                self.W.charge(1,kind='actual novel recurrent signature partition moment')
                if type(k)is not int or k<-1:raise ValueError('actual canonical source class index')
                if k<0:continue
                n+=1;d=D.get(k)
                if d is None:
                    if k!=len(D):raise ValueError('canonical restricted-growth source partition required')
                    H.add(2);d=Stats(self.S);D[k]=d
                if y not in d.D:H.add(2)
                d.add(y,1,j)
            for d in D.values():
                u,r,z=mixture_upper(d,self.bits);U+=u;H.add(1+len(self.answers));w=[F(0)]*(len(self.answers)+1);w[0]=r
                for y,x in z:w[1+y]=x
                A.append(tuple(w))
            q=Bound(P,min(U,self.raw_ceiling),tuple(A),len(A),n);self.stats['novel']+=1
            try:self.A.add(self.N+1+len(A)*(len(self.answers)+2));self.cache[P]=q
            except REFUSALS:self.stats['cache_refused']+=1
            return q
        finally:H.close()

    def full(self,R):
        self._bind(R);self.W.charge(self.N*(1+len(R.reads)),kind='actual full recurrent signature canonical quotient')
        return self.bound(partition(R.rows))

    def screen(self,R,fee_floor,*,required=0):
        if type(fee_floor)is not int:raise ValueError('actual certified full mandatory code-bit ticks')
        try:
            q=self.full(R);U=q.upper
            return dict(partition=q.partition,upper=U,paid_upper=U-fee_floor,excluded=U-fee_floor<=required,classes=q.classes,complete=True)
        except REFUSALS:
            # No unknown raw likelihood ever used to certify tighter U.
            return dict(partition=None,upper=self.raw_ceiling,paid_upper=self.raw_ceiling-fee_floor,excluded=self.raw_ceiling-fee_floor<=required,classes=None,complete=False)

    def selected(self,C,reads,sigs,keys):
        """Same exact deployed old-fallback subset law. Map canonical
        rate proposals to actual physical signature bytes, not source
        group IDs. All actual complete CP repricing unchanged.
        """
        self.bind_chart(C);self.W.charge(self.N*(1+len(reads)),kind='actual selected recurrent signature canonical quotient')
        P=partition(sigs,missing_neutral=True);q=self.bound(P);R={};U={};V={}
        for z,k in zip(P,keys):
            if z<0:
                if k is not None:raise ValueError('actual missing-readout old fallback')
                continue
            if k is None:raise ValueError('actual physical live signature')
            if z in U and U[z]!=k or k in V and V[k]!=z:raise ValueError('actual physical signature/class bijection')
            U[z]=k;V[k]=z;R[k]=q.rows[z]
        if len(R)!=q.classes:raise ValueError('actual signature codec does not preserve class equality')
        return q.upper,MappingProxyType(R)
