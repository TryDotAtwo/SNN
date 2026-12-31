"""Exact rational observable test ledger for finite frozen causal
raw model domain. Statistical excitation, not a replacement for
proper prediction: rejected true model probability controlled only
under declared class and actual conditional event probabilities.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from itertools import combinations
from hashlib import sha256

def uv(n):
    if type(n)!=int or n<0:raise ValueError("uint")
    b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def blob(w):return uv(len(w))+w
def wireq(q):
    q=F(q);n=q.numerator;return uv(2*n if n>=0 else -2*n-1)+uv(q.denominator)
def interval(q):
    if isinstance(q,(tuple,list)):
        if len(q)!=2:raise ValueError("probability enclosure")
        l,h=map(F,q)
    else:l=h=F(q)
    if not 0<=l<=h<=1:raise ValueError("actual conditional probability enclosure")
    return l,h
def endpoints(A,B):
    l,h=A;a,b=B
    if l>b:return l,b
    if a>h:return h,a
    return F(0),F(0) # no certified gap, no evidence
def positive_threshold(delta):
    """Integer K with exp(-K)<=2^-K<=delta; exact conservative
    rational threshold, no approximate log or guessed significance."""
    q=F(delta)
    if not 0<q<1:raise ValueError("actual error contract")
    k=0;p=F(1)
    while p>q:p/=2;k+=1
    return k
@dataclass(frozen=True)
class Pair:
    S:F=F(0);V:F=F(0);tests:int=0
    def step(self,A,B,y):
        a,b=endpoints(A,B);d=a-b;return Pair(self.S+d*(y-(a+b)/2),self.V+d*d,self.tests+1)
    def evidence(self):return -2*self.S+self.V/2,2*self.S+self.V/2
class Ledger:
    """Test words are actual raw future cylinder descriptors,
    chosen predictably from currently observed history and frozen
    candidate predictions. Exactly one nonoverlap test outstanding.
    Directed intervals contain candidate p=P(next bytes start w | ALL observed past), including
    proper external stopping law. No hidden labels or answer length.
    """
    def __init__(self,codes,delta,pairs=None):
        C=tuple(map(bytes,codes));N=len(C)
        if not N or len(set(C))!=N:raise ValueError("finite frozen CP domain")
        self.ident=tuple(sha256(w).digest()for w in C);self.cp_bytes=sum(map(len,C));self.N=N;self.delta=F(delta)
        if not 0<self.delta<1:raise ValueError("actual simultaneous error contract")
        self.active=set(range(N));E=tuple(combinations(range(N),2))if pairs is None else tuple(pairs)
        if len(set(E))!=len(E)or any(type(a)!=int or type(b)!=int or not 0<=a<b<N for a,b in E):raise ValueError("actual comparison graph")
        D=Counter(x for e in E for x in e);self.degree=max(D.values(),default=1);self.K=positive_threshold(self.delta/self.degree)
        self.pairs={e:Pair()for e in E};self.pending=None;self.tests=0;self.bytes=0;self.reasons={};self.refused=False
    def exclude_zero_prefix(self,i,upper):
        # Caller certifies actual bound on same CP's whole observed
        # raw prefix; undefined conditional tests are not fabricated.
        if self.pending is not None or i not in self.active or F(upper)!=0:raise ValueError("exact zero prefix certificate")
        self.active.remove(i);self.reasons[i]=('zero observed prefix mass',self.tests)
    def issue(self,w,predictions):
        if self.pending is not None or not self.active:raise ValueError("no overlapping or empty-candidate tests")
        w=bytes(w);P={i:interval(q)for i,q in predictions.items()}
        if not w or set(P)!=self.active:raise ValueError("actual causal test probabilities")
        # No outcome yet. These probabilities must be frozen before
        # the tested raw bytes. Caller binds actual proper CP observer.
        self.pending=(w,0,tuple(sorted(P.items())))
    def observe(self,y):
        """Consume actual raw byte (0..255) or external STOP=None.
        A cylinder settles on first mismatch or complete word; no
        tested byte is reused by later tests. Non-tested bytes still
        must advance each actual model via its own causal observer."""
        if y is not None and (type(y)!=int or not 0<=y<256):raise ValueError("raw symbol")
        if self.pending is None:
            if y is not None:self.bytes+=1
            return None
        w,j,P=self.pending
        if y is not None:self.bytes+=1
        if y==w[j]:
            j+=1
            if j<len(w):self.pending=(w,j,P);return None
            z=1
        else:z=0
        self.pending=None;self._settle(dict(P),z);return z
    def _settle(self,P,y):
        # Snapshot all pairs before any eliminations from this outcome.
        gone={}
        for i,(l,h)in P.items():
            if y==1 and h==0 or y==0 and l==1:gone[i]=('zero observed test mass',self.tests)
        for e,S in self.pairs.items():
            a,b=e
            if a not in P or b not in P:continue
            T=S.step(P[a],P[b],F(y));self.pairs[e]=T;x,z=T.evidence()
            if x>=self.K:gone[a]=('paired causal test',e,str(x),self.tests)
            if z>=self.K:gone[b]=('paired causal test',e,str(z),self.tests)
        for i,r in gone.items():
            self.active.discard(i);self.reasons[i]=r
        self.tests+=1
    def certify(self,unsafe):
        """unsafe is exact semantic property failure set on declared
        target histories/continuations, computed from actual models,
        NOT inferred from test labels. Statistical safe quotient
        only conditional on true CP in initial finite class."""
        U=set(unsafe)
        if any(type(i)!=int or not 0<=i<self.N for i in U):raise ValueError("actual semantic failure set")
        if not self.active:return dict(status='class rejected / unresolved',active=(),delta=str(self.delta))
        x=tuple(sorted(U&self.active))
        return dict(status='statistical certificate'if not x else'unresolved',unsafe_survivors=x,active=tuple(sorted(self.active)),delta=str(self.delta))
    def wire_state(self):
        z=b'RPT1'+uv(self.N)+b''.join(self.ident)+wireq(self.delta)+uv(self.K)+uv(len(self.active))+b''.join(uv(i)for i in sorted(self.active))+uv(len(self.pairs))
        for (a,b),P in sorted(self.pairs.items()):z+=uv(a)+uv(b)+wireq(P.S)+wireq(P.V)+uv(P.tests)
        if self.pending is None:return z+b'\0'
        w,j,P=self.pending;return z+b'\1'+blob(w)+uv(j)+uv(len(P))+b''.join(uv(i)+wireq(l)+wireq(h)for i,(l,h)in P)
    def report(self):
        return dict(models=self.N,actual_external_cp_bytes_sum=self.cp_bytes,active=tuple(sorted(self.active)),comparison_pairs=len(self.pairs),pair_degree=self.degree,threshold=self.K,
            tests=self.tests,raw_bytes_observed=self.bytes,actual_named_state_bytes=len(self.wire_state()),rejected=self.reasons,
            excitation=tuple((a,b,str(P.V),P.tests)for (a,b),P in sorted(self.pairs.items())))

