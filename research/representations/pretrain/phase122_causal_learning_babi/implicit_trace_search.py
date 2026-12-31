"""Implicit finite product edit search by exact dynamic trace cylinders.

Complete instrumented deterministic source execution fixes only actually
read parameter cells; all assignments agreeing there reproduce entire
demand DAG/output. Distinct actual full trace cylinders disjoint.
Evaluate one representative, optimize actual physical code over free
cells (exact additive or declared coupled price oracle), remove whole
cylinder. Disjoint boxes ordinarily; if fragmentation exceeds named
retention, exact clause-complement search, no Cartesian enumeration
required when actual trace count small. Worst-case exponential/SAT.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from itertools import product
from math import prod
from types import MappingProxyType
from dynamic_edit_compiler import Menu,snapshot,Read,ABSENT
from reward_transducer_search import Meter,Refuse

class Domain:
    def __init__(self,base,choices):
        self.base=MappingProxyType(dict(base));self.cells=tuple(choices);self.values=tuple(tuple(dict.fromkeys(choices[k]))for k in self.cells);self.ids={k:i for i,k in enumerate(self.cells)}
        if any(not X for X in self.values):raise ValueError('nonempty finite cell domains')
        self.full=self.values
    def assignment(self,box):return {k:X[0]for k,X in zip(self.cells,box)}
    def fixes(self,reads):
        return tuple((reads[k],)if k in reads else X for k,X in zip(self.cells,self.values))
    def contains(self,box,A):return all(k in A and A[k]in X for k,X in zip(self.cells,box))
    def constraint(self,box):
        return {i:frozenset(X)for i,X in enumerate(box)if len(X)!=len(self.full[i])}
    @property
    def size(self):return prod(map(len,self.values))

def size(B):return prod(map(len,B))
def records(B):return sum(len(X)+1 for X in B)

def subtract(B,C):
    """Disjoint product boxes B minus C; C an arbitrary product subdomain.
    Only intersection constraints emitted, no value-order heuristic."""
    I=tuple(tuple(x for x in X if x in set(Y))for X,Y in zip(B,C))
    if any(not X for X in I):return (B,)
    A=[];P=list(B)
    for j,(X,Y)in enumerate(zip(B,I)):
        Z=tuple(x for x in X if x not in set(Y))
        if Z:
            Q=P.copy();Q[j]=Z;A.append(tuple(Q))
        P[j]=Y
    return tuple(A)

def uncovered(D,excluded,meter):
    """Exact complement of union of product conjunctions as finite
    clause problem. At least one constrained cell must differ in each
    excluded box. No external solver or guessed depth; cap refusal."""
    n=len(D.cells);P={}
    def go(E):
        meter.charge()
        if any(not C for C in E):return None
        if not E:return {D.cells[i]:P.get(i,D.values[i][0])for i in range(n)}
        freq=Counter(i for C in E for i in C);i=min(freq,key=lambda i:(-freq[i],len(D.values[i]),i))
        for v in D.values[i]:
            meter.charge();P[i]=v;R=[];bad=False
            for C in E:
                meter.charge()
                if i not in C:R.append(C)
                elif v in C[i]:
                    A={j:X for j,X in C.items()if j!=i}
                    if not A:bad=True;break
                    R.append(A)
                # Otherwise this excluded conjunction already violated.
            if not bad:
                A=go(R)
                if A is not None:return A
        P.pop(i,None);return None
    try:return go(tuple(excluded))
    except RecursionError as e:raise Refuse('reference clause recursion cap')from e

@dataclass(frozen=True)
class PriceResult:
    lower:int
    assignment:dict
    actual:int
    complete:bool

class AdditivePrice:
    """Actual proven additive code field tariff on this product domain.
    Optional physical encoder replay checks selected assignment. Do not
    use for zlib/shared code unless caller proves separable exact price."""
    def __init__(self,D,constant,costs,actual=None):
        self.D=D;self.constant=int(constant);self.cost={k:dict(v)for k,v in costs.items()};self.actual=actual
        if any(type(self.cost[k][v])is not int for k,X in zip(D.cells,D.values)for v in X):raise ValueError('actual integer bits')
    def lower(self,B):return self.constant+sum(min(self.cost[k][v]for v in X)for k,X in zip(self.D.cells,B))
    def minimize(self,B,meter):
        meter.charge(sum(map(len,B)));A={k:min(X,key=lambda v:self.cost[k][v])for k,X in zip(self.D.cells,B)};f=self.lower(B)
        if self.actual is not None and self.actual(A)!=f:raise ValueError('actual additive physical tariff mismatch')
        return PriceResult(f,A,f,True)

class EnumeratedPrice:
    """Arbitrary actual physical encoder, safe lower callback; exact
    finite code minimization when budget permits, feasible upper else."""
    def __init__(self,D,actual,lower):
        self.D=D;self.actual=actual;self._lower=lower
    def lower(self,B):
        x=self._lower(B)
        if type(x)is not int:raise ValueError('exact integer physical lower bits')
        return x
    def minimize(self,B,meter):
        a=self.D.assignment(B);f=self.actual(a);l=self.lower(B);done=True
        if type(f)is not int:raise ValueError('actual integer physical bits')
        try:
            for X in product(*B):
                meter.charge();A=dict(zip(self.D.cells,X));p=self.actual(A)
                if type(p)is not int:raise ValueError('actual integer physical bits')
                if p<f:a,f=A,p
        except Refuse:done=False
        if l>f:raise AssertionError('unsafe physical lower')
        return PriceResult(f if done else l,a,f,done)

def paid(raw,fee):return F(raw)/(1<<fee)if fee>=0 else F(raw)*(1<<-fee)

def trace_cylinder(L,D,A,roots,unit,combine,meter):
    M=Menu(D.base,(A,));S=snapshot(L,M,0,roots,meter);R={};v=unit
    for n in roots:v=combine(v,S.records[n][0])
    for _,T in S.records.values():
        for q,x in T:
            if isinstance(q,Read):
                if q.cell in R and R[q.cell]!=x:raise ValueError('mutable parameter outside pure contract')
                R[q.cell]=x
    B=D.fixes(R)
    if not D.contains(B,A):raise AssertionError('actual cylinder representative')
    return F(v),B,R

@dataclass(frozen=True)
class Result:
    assignment:dict|None
    lower:F
    upper:F|None
    complete:bool # entire structure cover AND all relevant code prices
    traces:int
    route:str
    unresolved_prices:int
    work:int
    peak_named:int

def search(L,D,roots,unit,combine,price,meter,incumbent=F(1),raw_upper=None,trace_callback=None):
    """Exact positive rational source objective with actual physical fee.
    raw_upper(box) optional certified rational bound (never guessed).
    Whole trace cylinder source law constant; code free choices may
    differ, must reprice. Callback receives source-only trace evidence.
    """
    roots=tuple(roots);best=F(incumbent);bestA=None;U=best;frontier=[D.full]if records(D.full)<=meter.records else[];excluded=[];route='disjoint boxes'if frontier else'clause complement';traces=unresolved=0;done=True;fragment=False;ret=0
    def bound(B):
        meter.charge()
        return None if raw_upper is None else paid(F(raw_upper(B)),price.lower(B))
    globalU=bound(D.full)
    def exclude(B):
        nonlocal ret
        E=D.constraint(B);n=1+sum(len(X)+1 for X in E.values());meter.charge(0,ret+n);ret+=n;excluded.append(E)
    # Retain picked box until whole cylinder subtraction; otherwise
    # its unmatching assignments would be lost. In clause mode no box.
    def next_A():
        nonlocal frontier
        if route=='clause complement':return uncovered(D,excluded,meter)
        while frontier:
            j=len(frontier)-1 if raw_upper is None else max(range(len(frontier)),key=lambda i:bound(frontier[i]));B=frontier[j]
            u=bound(B)
            if u is not None and u<=best:frontier.pop(j);exclude(B);continue
            return D.assignment(B)
        return None
    try:
        while True:
            meter.charge();A=next_A()
            if A is None:break
            raw,C,R=trace_cylinder(L,D,A,roots,unit,combine,meter)
            if raw<=0:raise ValueError('positive exact source factor')
            traces+=1;lo=price.lower(C);u=paid(raw,lo)
            if u>best:
                p=price.minimize(C,meter)
                if not D.contains(C,p.assignment)or p.lower>p.actual:raise ValueError('actual price oracle certificate')
                v=paid(raw,p.actual);z=paid(raw,p.lower)
                if v>best:best=v;bestA=dict(p.assignment)
                if not p.complete:unresolved+=1;U=max(U,z)
                else:
                    if p.lower!=p.actual:raise AssertionError('exact price')
                    U=max(U,v)
            if trace_callback:trace_callback(C,R,raw,u)
            exclude(C)
            if route=='disjoint boxes':
                Q=[];nr=0
                for B in frontier:
                    meter.charge();A0=subtract(B,C)
                    for b in A0:
                        nr+=records(b)
                        if ret+nr>meter.records:
                            fragment=True;break
                        Q.append(b)
                    if fragment:break
                if fragment:frontier=[];route='clause complement'
                else:frontier=Q;meter.charge(0,ret+nr)
    except Refuse:done=False
    return Result(bestA,best,max(best,U,globalU)if not done and globalU is not None else None if not done else max(best,U),done and (not unresolved or U<=best),traces,route,unresolved,meter.work,meter.peak)

