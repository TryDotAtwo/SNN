"""Normalized causal atom composition emitters.
Finite atom distribution from latent semantic parse, invalid branch fallback.
Fixed causal horizon (all branches consume same block incl base tail) or
stopped variable atom length (exact semi-Markov evidence DAG).
No horizon/availability determined by unobserved target.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache
from itertools import product

@dataclass(frozen=True)
class AtomLaw:
    base:F
    atoms:tuple # distinct (nonempty finite raw bytes, exact mass)
    def __post_init__(self):
        assert isinstance(self.base,(int,F)) and self.base>=0
        assert all(isinstance(w,bytes) and w and isinstance(p,(int,F)) and p>=0 for w,p in self.atoms)
        assert len(set(w for w,p in self.atoms))==len(self.atoms)
        assert self.base+sum(p for w,p in self.atoms)==1
    @classmethod
    def combine(cls,base,atoms):
        d=defaultdict(F)
        for w,p in atoms:
            assert isinstance(p,(int,F)) and p>=0 and isinstance(w,bytes) and w
            if p:d[w]+=F(p)
        return cls(F(base),tuple(sorted(d.items())))

def law_from_values(values,render,gate):
    """values: exact unnormalized semantic distribution, tagged or other
    declared input to pure renderer. render(v)->nonempty finite bytes or None
    (explicit invalid/unavailable). Gate exact. No normalize success-only.
    """
    assert isinstance(gate,(int,F)) and 0<=gate<=1
    gate=F(gate)
    if not values or not gate:return AtomLaw(F(1),())
    assert all(isinstance(v,(int,F)) and v>=0 for v in values.values())
    Z=sum(values.values())
    if not Z:return AtomLaw(F(1),())
    b=1-gate;d=defaultdict(F)
    for v,w in values.items():
        if not w:continue
        raw=render(v);m=gate*w/Z
        if raw is None:b+=m
        else:
            assert isinstance(raw,bytes) and raw
            d[raw]+=m
    return AtomLaw.combine(b,d.items())

class Range:
    def __init__(self,q):
        self.q=tuple(q);assert all(isinstance(x,(F,int)) and 0<x<=1 for x in q)
        self.blocks={};self.ranges={}
    def block(self,s,n):
        k=(s,n)
        if k not in self.blocks:
            self.blocks[k]=F(self.q[s]) if n==1 else self.block(s,n//2)*self.block(s+n//2,n//2)
        return self.blocks[k]
    def __call__(self,s,t):
        key=(s,t)
        if key not in self.ranges:
            a=F(1)
            while s<t:
                n=1<<((t-s).bit_length()-1)
                if s:n=min(n,s&-s)
                a*=self.block(s,n);s+=n
            self.ranges[key]=a
        return self.ranges[key]

def stopped_score(doc,q,provider,relative=True):
    """provider(raw_prefix)->proper AtomLaw. Background emits exactly 1 raw
    byte, each chosen atom emits whole finite string, no nested selection
    until atom finishes. Observed final prefix can lie inside atom.
    """
    assert len(doc)==len(q);T=len(doc);B=Range(q)
    alpha=[F(0)]*(T+1);alpha[0]=F(1);tests=0;arcs=0
    for s in range(T):
        m=alpha[s]
        if not m:continue
        law=provider(doc[:s]);alpha[s+1]+=m*law.base*(1 if relative else q[s]);arcs+=bool(law.base)
        suffix=doc[s:];r=T-s
        for w,p in law.atoms:
            tests+=1
            if not p:continue
            if len(w)<r and suffix.startswith(w):t=s+len(w)
            elif len(w)>=r and w.startswith(suffix):t=T # exact ending or censored, once
            else:continue
            alpha[t]+=m*p/(B(s,t) if relative else 1);arcs+=1
    return alpha[T],{'compatible_arcs':arcs,'atom_tests':tests,'baseline_ranges':len(B.ranges),'baseline_blocks':len(B.blocks)}

def stopped_observer_score(doc,q,matcher,relative=True):
    """Same law without enumerating literal atoms. matcher(prefix,suffix)
    is an EVIDENCE evaluator, not model source selection. It returns exact
    base mass and mapping k->atom mass: for 1<=k<len(suffix), mass of entire
    atom == suffix[:k]; k=len(suffix), all atoms starting entire suffix
    (full and censored). Must arise from one proper prefix-only atom law.
    """
    T=len(doc);assert len(q)==T;B=Range(q);a=[F(0)]*(T+1);a[0]=F(1)
    for s in range(T):
        if not a[s]:continue
        base,ends=matcher(doc[:s],doc[s:]);assert 0<=base<=1 and sum(ends.values())<=1-base
        a[s+1]+=a[s]*base*(1 if relative else q[s])
        for k,p in ends.items():
            assert 1<=k<=T-s and p>=0
            a[s+k]+=a[s]*p/(B(s,s+k) if relative else 1)
    return a[T]

def stopped_interval_score(doc,q,matcher,relative=True):
    # Each arc interval encloses actual compatible event mass of same law.
    # Correlations ignored for bound only; no renormalization. Upper may
    # exceed normalized mass; clip only under proven baseline scaling.
    T=len(doc);assert len(q)==T;B=Range(q);l=[F(0)]*(T+1);u=l.copy();l[0]=u[0]=F(1)
    for s in range(T):
        if not u[s]:continue
        base,ends=matcher(doc[:s],doc[s:]);a,b=base;assert 0<=a<=b<=1
        v=1 if relative else q[s];l[s+1]+=l[s]*a*v;u[s+1]+=u[s]*b*v
        for k,(a,b) in ends.items():
            assert 1<=k<=T-s and 0<=a<=b<=1
            v=1/B(s,s+k) if relative else F(1)
            l[s+k]+=l[s]*a*v;u[s+k]+=u[s]*b*v
    bound=1/B(0,T) if relative else F(1)
    return l[T],min(u[T],bound)

def stopped_extensions(doc,q,provider,relative=True):
    """All one-byte extensions from one completed-boundary forward pass.
    Return A,C,Z: P(prefix+b) = A*q_next(b)+C[b] in absolute units,
    or divided by B(prefix) when relative=True. Z=P(prefix) same units.
    Exact ending atoms enter boundary T; only STRICT longer atoms pending.
    """
    T=len(doc);assert T==len(q);B=Range(q);a=[F(0)]*(T+1);a[0]=F(1);C=defaultdict(F)
    for s in range(T):
        if not a[s]:continue
        law=provider(doc[:s]);a[s+1]+=a[s]*law.base*(1 if relative else q[s])
        suffix=doc[s:];r=T-s
        for w,p in law.atoms:
            if len(w)<=r and suffix.startswith(w):
                t=s+len(w);a[t]+=a[s]*p/(B(s,t) if relative else 1)
            elif len(w)>r and w.startswith(suffix):
                C[w[r]]+=a[s]*p/(B(s,T) if relative else 1)
    fresh=provider(doc);A=a[T]*fresh.base
    for w,p in fresh.atoms:C[w[0]]+=a[T]*p
    return A,dict(C),A+sum(C.values())

def fixed_horizon_law(law,H,long='fallback'):
    assert isinstance(H,int) and H>=1 and long in ('fallback','truncate')
    base=law.base;d=defaultdict(F)
    for w,p in law.atoms:
        if len(w)>H and long=='fallback':base+=p
        else:d[w[:H]]+=p
    return AtomLaw.combine(base,d.items())

def block_mass(obs,q,law,H,relative=True,long='fallback'):
    """A causal block of H raw bytes: select base or atom. Short atom emits
    w, then proper base tail until H; all branches suppress intermediate
    source starts. Too-long atom fallback/truncation explicit. obs is
    observed block prefix len<=H (never used to select H).
    """
    r=len(obs);assert r<=H and r==len(q);B=Range(q);law=fixed_horizon_law(law,H,long)
    z=law.base*(1 if relative else B(0,r))
    for w,p in law.atoms:
        k=min(r,len(w))
        if w[:k]!=obs[:k]:continue
        z+=p/B(0,k) if relative else p*B(k,r)
    return z

def fixed_score(doc,q,provider,relative=True,long='fallback'):
    """provider(prefix)->(causal H, proper AtomLaw), deterministic block
    schedule since H depends only on observed prefix, not branch or target.
    Candidate-specific H requires replay whole schedule.
    """
    assert len(doc)==len(q);s=0;z=F(1);blocks=0
    while s<len(doc):
        H,law=provider(doc[:s]);assert isinstance(H,int) and H>=1
        r=min(H,len(doc)-s)
        z*=block_mass(doc[s:s+r],q[s:s+r],law,H,relative,long)
        s+=H;blocks+=1
    return z,{'blocks':blocks}

def block_extension(obs,q,law,H,relative=True,long='fallback'):
    """Within a fixed block (r<H) next extension sparse mixture A q+C."""
    r=len(obs);assert r<H and r==len(q);B=Range(q);law=fixed_horizon_law(law,H,long)
    A=law.base*(1 if relative else B(0,r));C=defaultdict(F)
    for w,p in law.atoms:
        k=min(r,len(w))
        if w[:k]!=obs[:k]:continue
        m=p/B(0,k) if relative else p*B(k,r)
        if len(w)>r:C[w[r]]+=m
        else:A+=m
    return A,dict(C),A+sum(C.values())

def fixed_extensions(doc,q,provider,relative=True,long='fallback'):
    # Replay preceding complete blocks, then within-block posterior or new
    # causal block at exact boundary. No need output target length.
    assert len(doc)==len(q);T=len(doc);s=0;z=F(1)
    while True:
        H,law=provider(doc[:s]);assert isinstance(H,int) and H>=1
        r=T-s
        if r<H:
            A,C,Z=block_extension(doc[s:T],q[s:T],law,H,relative,long)
            return z*A,{b:z*p for b,p in C.items()},z*Z
        z*=block_mass(doc[s:s+H],q[s:s+H],law,H,relative,long);s+=H

def common_horizon(laws):
    # Derived entirely from finite declared source support, not target.
    # At least one raw byte even if no atom proposal.
    return max([1]+[len(w) for law in laws for w,p in law.atoms if p])

def controls():
    def provider(prefix):
        if len(prefix)%2:return AtomLaw.combine(F(1,4),((b'a',F(1,4)),(b'ba',F(1,2))))
        return AtomLaw.combine(F(1,3),((b'ab',F(1,3)),(b'b',F(1,6)),(b'aaa',F(1,6))))
    def blocks(prefix):return 1+len(prefix)%2,provider(prefix)
    def matcher(prefix,suffix):
        law=provider(prefix);r=len(suffix);d=defaultdict(F)
        for w,p in law.atoms:
            if len(w)<r and suffix.startswith(w):d[len(w)]+=p
            elif len(w)>=r and w.startswith(suffix):d[r]+=p
        return law.base,dict(d)
    n=0
    for T in range(5):
        for mode in ('stopped','fallback','truncate'):
            total=F(0)
            for bits in product(b'ab',repeat=T):
                x=bytes(bits);q=[F(1,2)]*T
                if mode=='stopped':
                    z,_=stopped_score(x,q,provider,False);r,_=stopped_score(x,q,provider,True)
                    assert r==z*2**T==stopped_observer_score(x,q,matcher)
                    a,c,t=stopped_extensions(x,q,provider,False)
                    def ext(x):return stopped_score(x,[F(1,2)]*len(x),provider,False)[0]
                else:
                    z,_=fixed_score(x,q,blocks,False,mode);r,_=fixed_score(x,q,blocks,True,mode);assert r==z*2**T
                    a,c,t=fixed_extensions(x,q,blocks,False,mode)
                    def ext(x):return fixed_score(x,[F(1,2)]*len(x),blocks,False,mode)[0]
                assert t==z and all(a/2+c.get(b,0)==ext(x+bytes([b])) for b in b'ab')
                total+=z;n+=1
            assert total==1
    return {'prefix_law_checks':n}
