"""Population exact reconstruction of bounded deterministic predictive
classes from a raw prefix-cylinder oracle, no hidden state labels.
Worst-case total queried word length exponential; explicit cap and
unresolved fallback. Finite-state predictive bound is NOT a hidden
HMM state bound.
"""
from fractions import Fraction as F
from itertools import product
from dataclasses import dataclass
from collections import deque,Counter
from raw_predictive_certify import uv,blob,wireq

class Refused(Exception):pass
class Oracle:
    def __init__(self,call,*,max_queries=None,max_query_bytes=None,max_cache_bytes=None):
        self.call=call;self.qcap=max_queries;self.bcap=max_query_bytes;self.ccap=max_cache_bytes;self.D={};self.bytes=0;self.queries=0;self.cache_bytes=0;self.hits=0
    def prob(self,w):
        w=bytes(w)
        if w in self.D:self.hits+=1;return self.D[w]
        if self.qcap is not None and self.queries>=self.qcap or self.bcap is not None and self.bytes+len(w)>self.bcap:raise Refused("actual raw cylinder query cost")
        self.queries+=1;self.bytes+=len(w);q=F(self.call(w))
        if not 0<=q<=1:raise ValueError("proper actual prefix mass")
        n=len(blob(w))+len(wireq(q))
        if self.ccap is None or self.cache_bytes+n<=self.ccap:self.D[w]=q;self.cache_bytes+=n
        return q
    def report(self):return dict(cylinder_queries=self.queries,total_queried_word_bytes=self.bytes,cache_hits=self.hits,named_cache_bytes=self.cache_bytes)

@dataclass(frozen=True)
class Predictive:
    alphabet:tuple;rows:tuple;transitions:tuple;representatives:tuple
    def __post_init__(self):
        A=tuple(self.alphabet);R=tuple(tuple(map(F,q))for q in self.rows);T=tuple(tuple(q)for q in self.transitions)
        if not A or A!=tuple(sorted(set(A)))or any(type(y)!=int or not 0<=y<256 for y in A)or not R or len(R)!=len(T):raise ValueError("actual predictive table")
        for q,z in zip(R,T):
            if len(q)!=len(A)+1 or len(z)!=len(A)or any(x<0 for x in q)or sum(q)!=1:raise ValueError("proper predictive row")
            if any((v is not None) != bool(p) or v is not None and (type(v)!=int or not 0<=v<len(R))for p,v in zip(q,z)):raise ValueError("actual supported transitions")
        object.__setattr__(self,'alphabet',A);object.__setattr__(self,'rows',R);object.__setattr__(self,'transitions',T)
    def law(self,s):return self.rows[s] # alphabet + STOP
    def step(self,s,y):
        p=self.rows[s][self.alphabet.index(y)]
        return None if not p else self.transitions[s][self.alphabet.index(y)]
    def prefix(self,w):
        p=F(1);s=0
        for y in w:
            j=self.alphabet.index(y);q=self.rows[s][j]
            if not q:return F(0)
            p*=q;s=self.transitions[s][j]
        return p
    def wire(self):
        # Actual offered direct portable predictive table; not global
        # minimum CP. Representatives are training-only witnesses.
        return b'RPF1'+uv(len(self.alphabet))+bytes(self.alphabet)+uv(len(self.rows))+b''.join(b''.join(map(wireq,R))+b''.join(uv(0 if v is None else 1+v)for v in T)for R,T in zip(self.rows,self.transitions))
    @classmethod
    def load(cls,w):
        w=bytes(w);i=4
        if w[:4]!=b'RPF1':raise ValueError("predictive wire")
        def u():
            nonlocal i
            j=i;n=0;s=0
            while True:
                if i>=len(w):raise ValueError("truncated predictive wire")
                a=w[i];i+=1;n|=(a&127)<<s;s+=7
                if a<128:break
            if w[j:i]!=uv(n):raise ValueError("canonical uint")
            return n
        n=u()
        if i+n>len(w):raise ValueError("alphabet frame")
        A=tuple(w[i:i+n]);i+=n;R=[];T=[]
        for _ in range(u()):
            Q=[]
            for j in range(n+1):
                a,b=u(),u()
                if a&1:raise ValueError("negative predictive probability")
                Q.append(F(a//2,b))
            R.append(tuple(Q));v=tuple(u()for j in range(n));T.append(tuple(x-1 if x else None for x in v))
        M=cls(A,tuple(R),tuple(T),())
        if i!=len(w)or M.wire()!=w:raise ValueError("canonical predictive table")
        return M
def words(A,L):
    yield b''
    for l in range(1,L+1):
        for w in product(A,repeat=l):yield bytes(w)
class Reconstruct:
    """Given <=m actual distinct predictive future laws from reset,
    all exact equality tests of length <=m−1 suffice. Adaptive early
    mismatch and cache, no guarantee polynomial word work. Training
    cap refusal leaves no unverified merge certificate."""
    def __init__(self,A,m,O):
        A=tuple(A)
        if not A or tuple(sorted(set(A)))!=A or any(type(y)!=int or not 0<=y<256 for y in A)or type(m)!=int or m<1:raise ValueError("finite actual predictive bound")
        self.A=A;self.m=m;self.O=O;self.reps=[b''];self.mass=[O.prob(b'')];self.rows=[];self.T=[];self.stats=Counter()
        if self.mass[0]!=1:raise ValueError("reset prefix mass")
    def same(self,h,p,r):
        k=self.reps[r];q=self.mass[r]
        for w in words(self.A,self.m-1):
            if not w:continue
            self.stats['test_comparisons']+=1
            if self.O.prob(h+w)*q!=self.O.prob(k+w)*p:
                self.stats['witness_differences']+=1;return False
        self.stats['certified_equal']+=1;return True
    def locate(self,h,p):
        for r,k in enumerate(self.reps):
            if h==k or self.same(h,p,r):return r
        if len(self.reps)>=self.m:raise ValueError("actual oracle violates stated predictive bound")
        self.reps.append(h);self.mass.append(p);return len(self.reps)-1
    def run(self):
        i=0
        while i<len(self.reps):
            h=self.reps[i];p=self.mass[i];R=[];T=[]
            for y in self.A:
                k=h+bytes((y,));q=self.O.prob(k)
                if q>p:raise ValueError("proper prefix monotonicity")
                R.append(q/p);T.append(self.locate(k,q)if q else None)
            if sum(R)>1:raise ValueError("proper complete/continued mass")
            R.append(1-sum(R));self.rows.append(tuple(R));self.T.append(tuple(T));i+=1
        M=Predictive(self.A,tuple(self.rows),tuple(self.T),tuple(self.reps))
        return M,dict(self.stats,states=len(M.rows),physical_direct_cp_bytes=len(M.wire()),complete=True,**self.O.report())

