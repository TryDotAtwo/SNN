"""Generic exact lazy stochastic expert routing, shared observed raw tape.
Reference rational small model. Persistent latent expert independent per q,
all provider state transitions depend on raw observations, not selection.
"""
from fractions import Fraction as F
from collections import Counter
from math import prod
from dataclasses import dataclass

def prior(p):
    p=tuple(map(F,p));assert p and all(x>=0 for x in p)and sum(p)==1;return p

class Provider:
    """Causal provider contract. law/factor observationally pure; observe
    advances on raw input even when latent expert was never selected.
    """
    def law(self,q):raise NotImplementedError
    def factor(self,q,y):return self.law(q)[y]
    def observe(self,q,y):raise NotImplementedError
@dataclass
class Slot:
    model:object
    cursor:int
    odds:dict
    boxes:dict

def cert(scores,unknown):
    """Exact robust greedy under only total unknown nonnegative expert mass.
    Smallest symbol-ID tie. Returns None if cannot certify."""
    assert scores and unknown>=0
    y=max(range(len(scores)),key=lambda k:(scores[k],-k))
    for z in range(len(scores)):
        if z==y:continue
        d=scores[y]-scores[z]
        if d<unknown or (z<y and d==unknown):return None
    return y

def fractional_box(W,a,b):
    """Exact min/max of shared-weight ratio over independent closed boxes.
    b*lower has positive sum. Sorted slopes threshold vertices."""
    assert len(W)==len(a)==len(b) and sum(bi*x[0]for bi,x in zip(b,W))>0
    I=[i for i in range(len(W))if a[i]or b[i]]
    I.sort(key=lambda i:(not bool(b[i]),a[i]/b[i]if b[i]else F(0)))
    def vertex(k,maximize):
        keep=[W[i][int((j>=k)==maximize)]for j,i in enumerate(I)]
        return sum(a[i]*w for i,w in zip(I,keep))/sum(b[i]*w for i,w in zip(I,keep))
    return min(vertex(k,False)for k in range(len(I)+1)),max(vertex(k,True)for k in range(len(I)+1))

def compare_power_two(x,bits):
    """Compare rational x>=0 to 2^bits without allocating huge exponents."""
    x=F(x);assert x>=0 and isinstance(bits,int)
    if not x:return -1
    a,b=x.numerator,x.denominator
    k=a.bit_length()-b.bit_length()
    if k<bits-1:return -1
    if k>bits+1:return 1
    if bits>=0:b<<=bits
    else:a<<=-bits
    return (a>b)-(a<b)

class Lazy:
    """All providers in a fixed positive-prior union. One exact reference
    full-support provider remains current. Provider cursor means BOTH state
    and all per-q evidence exact through that raw cut; later factors bounded.
    """
    def __init__(self,factories,pi,K,reference=0,always=(),bounds=None):
        self.factories=tuple(factories);self.pi=prior(pi);self.K=K;self.ref=reference
        assert len(self.pi)==len(self.factories)and min(self.pi)>0 and 0<=reference<len(self.pi)
        self.always=set(always)|{self.ref};assert self.always<=set(range(len(self.pi)))
        # Certified per-actual-symbol bounds from PUBLIC prefix information,
        # not a guessed probability. Default arbitrary proper law [0,1].
        self.bound= bounds if bounds is not None else lambda j,q,y,t:(F(0),F(1))
        self.reset()
    def reset(self):
        self.S=[Slot(f(),0,{}, {})for f in self.factories]
        self.t=0;self.offset=0;self.tape=[];self.cache={};self.factors={};self.log=Counter();self.states=set()
    def odds(self,j,q):return self.S[j].odds.get(q,F(1))
    def box(self,j,q):
        s=self.S[j]
        if q in s.boxes:return s.boxes[q]
        z=s.odds.get(q,F(1));return z,z
    def current(self,j):return self.S[j].cursor==self.t
    def catchup(self,j):
        s=self.S[j];assert s.cursor>=self.offset
        if s.cursor==self.t:return
        self.log['wake_calls']+=1
        for k in range(s.cursor,self.t):
            q,y,r=self.tape[k-self.offset]
            p=F(s.model.factor(q,y));assert 0<=p<=1
            s.odds[q]=s.odds.get(q,F(1))*p/r
            s.model.observe(q,y)
            self.log['replayed_factors']+=1;self.log['replayed_updates']+=1
        s.cursor=self.t
        # All missing evidence, across all q, materialized in same pass.
        for q,(a,b) in s.boxes.items():assert a<=self.odds(j,q)<=b
        s.boxes.clear()
    def law(self,j,q):
        self.catchup(j);key=j,q
        if key not in self.cache:
            v=tuple(map(F,self.S[j].model.law(q)))
            assert len(v)==self.K and all(x>=0 for x in v)and sum(v)==1
            self.cache[key]=v;self.log['full_laws']+=1
        return self.cache[key]
    def factor(self,j,q,y):
        self.catchup(j);key=j,q,y
        if (j,q)in self.cache:return self.cache[j,q][y]
        if key not in self.factors:
            p=F(self.S[j].model.factor(q,y));assert 0<=p<=1
            self.factors[key]=p;self.log['scalar_factors']+=1
        return self.factors[key]
    def greedy(self,q):
        I=set();v=[F(0)]*self.K
        def reveal(j):
            z=self.law(j,q);w=self.pi[j]*self.odds(j,q)
            for y,p in enumerate(z):v[y]+=w*p
            I.add(j)
        for j in sorted(self.always):reveal(j)
        while True:
            D=[j for j in range(len(self.pi))if j not in I]
            U=sum(self.pi[j]*self.box(j,q)[1]for j in D)
            y=cert(v,U)
            if y is not None:
                self.log['greedy_calls']+=1
                self.log['greedy_omitted_laws']+=len(D)
                return y
            # No universal cost-optimal order theorem. Largest remaining
            # certified mass is a transparent heuristic.
            j=max(D,key=lambda j:self.pi[j]*self.box(j,q)[1])
            reveal(j)
    def score(self,q,y):
        """Exact normalized conditional probability; all contributing latent
        evidence/factors must be resolved, unlike greedy-only."""
        W=[]
        for j in range(len(self.pi)):
            self.catchup(j);W.append(self.pi[j]*self.odds(j,q))
        p=sum(w*self.factor(j,q,y)for j,w in enumerate(W))/sum(W)
        self.log['exact_scores']+=1;return p
    def observe(self,q,y,keep=()):
        assert 0<=y<self.K
        I=set(keep)|self.always|{j for j,q0 in self.cache}|{j for j,q0,y0 in self.factors}
        r=self.factor(self.ref,q,y);assert r>0
        # Score all current chosen providers at this *pre-observation* cut.
        P={j:self.factor(j,q,y)for j in I}
        for j,s in enumerate(self.S):
            if j in I:
                assert s.cursor==self.t;s.odds[q]=self.odds(j,q)*P[j]/r
                s.model.observe(q,y);s.cursor+=1
                self.log['eager_updates']+=1
            else:
                l,u=map(F,self.bound(j,q,y,self.t));assert 0<=l<=u<=1
                a,b=self.box(j,q);s.boxes[q]=(a*l/r,b*u/r)
                self.log['deferred_updates']+=1
        self.tape.append((q,y,r));self.t+=1;self.states.add(q)
        self.log['reference_factor_bits_peak']=max(self.log['reference_factor_bits_peak'],r.numerator.bit_length(),r.denominator.bit_length())
        self.log['tape_events_peak']=max(self.log['tape_events_peak'],len(self.tape))
        self.cache.clear();self.factors.clear()
        self.collect()
    def collect(self):
        k=min(s.cursor for s in self.S)-self.offset
        if k:
            self.log['tape_events_reclaimed']+=k
            self.log['tape_copy_events']+=len(self.tape)-k
            self.tape=self.tape[k:];self.offset+=k
    def all_current(self):
        for j in range(len(self.pi)):self.catchup(j)
        self.collect()
    def fit_compare(self,new,delta_bits):
        """Exact strict prior-only FIT comparison, common observed route.
        Bound all state ratios, wake providers only when decision unresolved.
        Absolute history/reference factors cancel. No change of provider menu.
        """
        new=prior(new);assert len(new)==len(self.pi)and isinstance(delta_bits,int)
        while True:
            l=u=F(1)
            for q in self.states:
                a,b=fractional_box([self.box(j,q)for j in range(len(new))],new,self.pi);l*=a;u*=b
            if compare_power_two(l,delta_bits)>0:return True
            if compare_power_two(u,delta_bits)<=0:return False
            I=[j for j in range(len(new))if not self.current(j)]
            assert I,"exact current state ratios could not remain unresolved"
            j=max(I,key=lambda j:sum(self.box(j,q)[1]-self.box(j,q)[0]for q in self.states))
            self.catchup(j);self.log['fit_wakes']+=1

class Summary:
    """Weighted deterministic transducer segment on finite declared state set.
    table[s]=(state after segment, exact per-q likelihood ratio products).
    Composition retains ALL evidence, not simply final state.
    """
    def __init__(self,table):
        self.table=table
    @classmethod
    def identity(cls,states):return cls({s:(s,{})for s in states})
    @classmethod
    def leaf(cls,states,event,transition,factor):
        q,y,r=event;assert r>0
        return cls({s:(transition(s,q,y),{q:F(factor(s,q,y))/r})for s in states})
    def then(self,T):
        Z={}
        for s,(u,A)in self.table.items():
            v,B=T.table[u];P=dict(A)
            for q,z in B.items():P[q]=P.get(q,F(1))*z
            Z[s]=v,P
        return Summary(Z)
    @classmethod
    def build(cls,states,events,transition,factor):
        S=tuple(states);E=tuple(events)
        T=[cls.leaf(S,x,transition,factor)for x in E]
        if not T:return cls.identity(S)
        while len(T)>1:
            T=[T[i].then(T[i+1])if i+1<len(T)else T[i]for i in range(0,len(T),2)]
        return T[0]

