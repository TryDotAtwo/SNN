"""Weighted inverse semantic joins on shared program holes.

For actual causal contexts, group existing reusable terms by their
exact values at each hole/use. A tuple of distinct VALUES defines a
rectangle of all corresponding program term choices. Compile local
semantic outcome and exact directed residual factor once per value
tuple (or complete sparse inverse + exact default). No Cartesian
PROGRAM grammar enumeration and no full candidate raw replay per
assignment. Shared multi-root skeleton holes stay tied. Adaptive
semantic fiber branch-and-bound, actual physical code price, finite
surrogate scope; actual changed causal replay remains sole admission
unless independent fixed trajectory/additivity proof.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from itertools import product
from math import prod
from copy import copy
from predictive_state_operations import Refused
from residual_inverse_witness import Leaf,Apply,Hole,Skeleton

class Domain:
    def __init__(self,choices):
        self.D=tuple(tuple(dict.fromkeys(a))for a in choices);self.n=len(self.D)
        if any(not a for a in self.D):raise ValueError('nonempty actual reusable term domains')
        self.full=tuple((1<<len(a))-1 for a in self.D)
    def assignment(self,box):
        if any(not m or m&(m-1)for m in box):raise ValueError('actual singleton hole assignment')
        return tuple(A[m.bit_length()-1]for A,m in zip(self.D,box))
    def decoded(self,box):return tuple(tuple(A[j]for j in bits(m))for A,m in zip(self.D,box))

def bits(m):
    while m:
        q=m&-m;yield q.bit_length()-1;m^=q

class Terms:
    """Actual total/typed pure reusable terms on causal program input
    context. No raw target in this ABI. Same context equals same input
    semantics by caller contract; optional exact memo, not hash-only.
    """
    def __init__(self,primitives,provider,W,cache_records=0,external=0):
        self.P={p.key:p for p in primitives};self.provider=provider;self.W=W;self.cap=cache_records;self.ext=external;self.C={}
        if cache_records<0:raise ValueError('declared optional term memo')
    def value(self,t,context):
        k=(t,context);hash(k);self.W.charge(1,self.ext+len(self.C),'residual_term_lookup')
        if k in self.C:return self.C[k]
        if isinstance(t,Leaf):v=self.provider(t.provider,context)
        elif isinstance(t,Apply):
            p=self.P[t.op]
            if tuple(x.sort for x in t.children)!=p.inputs or t.sort!=p.output:raise ValueError('actual typed reusable expression')
            v=p.run(tuple(self.value(x,context)for x in t.children))
        elif isinstance(t,Hole):raise ValueError('closed actual reusable term required')
        else:raise ValueError('actual executable term')
        hash(v)
        if len(self.C)<self.cap and self.ext+len(self.C)+1<=self.W.rc:self.C[k]=v
        return v

class Fibers:
    """Exact inverse index of actual term values by causal context.
    For multi-invocation factors caller value(hole,term,context) may
    return a vector of all actual required arguments, retaining ties.
    """
    def __init__(self,D,value,W,cache_records=0,external=0):self.D=D;self.value=value;self.W=W;self.cap=cache_records;self.ext=external;self.C={};self.ret=0
    def get(self,j,context):
        k=(j,context);hash(k)
        if k in self.C:self.W.charge(1,self.ext+self.ret,'residual_fiber_hit');return self.C[k]
        G={}
        for i,t in enumerate(self.D.D[j]):
            self.W.charge(1,self.ext+self.ret+2*len(G),'residual_fiber_values');v=self.value(j,t,context);hash(v);G[v]=G.get(v,0)|(1<<i)
        A=tuple(G.items());n=1+2*len(A)
        if self.ret+n<=self.cap and self.ext+self.ret+n<=self.W.rc:self.C[k]=A;self.ret+=n
        return A

@dataclass(frozen=True)
class Row:
    masks:tuple
    lo:int;hi:int
    def __post_init__(self):
        object.__setattr__(self,'masks',tuple(self.masks))
        if any(type(m)is not int or m<=0 for m in self.masks)or type(self.lo)is not int or type(self.hi)is not int or self.lo>self.hi:raise ValueError('actual residual rectangle interval')

class Factor:
    """Disjoint actual value-fiber rectangles on a finite domain.
    Optional exact DEFAULT on their complement; otherwise complement
    is invalid candidate (or direct complete cover). Caller/compiler
    must prove disjointness and coverage/default, not assume it from
    arbitrary user-supplied overlapping rectangles.
    """
    def __init__(self,scope,rows,default=None,multiplicity=1):
        self.scope=tuple(scope);self.R=tuple(rows);self.default=None if default is None else tuple(default);self.n=multiplicity
        if len(set(self.scope))!=len(self.scope)or any(type(j)is not int or j<0 for j in self.scope)or any(len(r.masks)!=len(self.scope)for r in self.R)or type(multiplicity)is not int or multiplicity<1:raise ValueError('actual factor scope/count')
        if self.default is not None and (len(self.default)!=2 or any(type(x)is not int for x in self.default)or self.default[0]>self.default[1]):raise ValueError('exact default interval')
        self.full=(1<<len(self.R))-1;P={j:{}for j in self.scope};T={};self.minlo=None
        for i,r in enumerate(self.R):
            for j,m in zip(self.scope,r.masks):P[j][m]=P[j].get(m,0)|(1<<i)
            T[r.hi]=T.get(r.hi,0)|(1<<i);self.minlo=r.lo if self.minlo is None else min(self.minlo,r.lo)
        self.proj=P;self.tiers=tuple(sorted(T.items(),reverse=True))
        if self.default is not None:self.minlo=self.default[0]if self.minlo is None else min(self.minlo,self.default[0])
        self.records=len(self.R)*(len(self.scope)+3)+sum(map(len,P.values()))+len(T)+len(self.scope)
    def key(self):return self.scope,self.R,self.default
    def restrict(self,Z,j,m,W,external=0):
        A=self.proj[j];W.charge(len(A),external,'residual_inverse_projection');q=0
        for a,z in A.items():
            if a&m:q|=z
        return Z&q
    def default_present(self,Z,box,W,external=0):
        if self.default is None:return False
        total=prod(box[j].bit_count()for j in self.scope);n=0
        for i in bits(Z):
            W.charge(len(self.scope)+1,external,'residual_inverse_complement');r=self.R[i]
            n+=prod((box[j]&m).bit_count()for j,m in zip(self.scope,r.masks))
        if n>total:raise AssertionError('non-disjoint inverse rectangle cover')
        return n<total
    def upper(self,Z,box,W,external=0):
        h=None
        for u,m in self.tiers:
            W.charge(1,external,'residual_inverse_tier')
            if Z&m:h=u;break
        if self.default_present(Z,box,W,external):h=self.default[1]if h is None else max(h,self.default[1])
        return None if h is None else self.n*h
    def exact(self,Z,box,W,external=0):
        if Z:
            if Z&(Z-1):raise AssertionError('actual singleton intersects overlapping rectangles')
            r=self.R[Z.bit_length()-1];return self.n*r.lo,self.n*r.hi
        return None if self.default is None else tuple(self.n*x for x in self.default)


def interval(x):
    if x is None:return None
    if hasattr(x,'lower')and hasattr(x,'upper'):a,b=x.lower,x.upper
    else:a,b=x
    if type(a)is not int or type(b)is not int or a>b:raise ValueError('directed exact integer residual interval')
    return a,b

def compile_factor(D,F0,scope,context,outcome,reward,W,*,inverse=None,default=None,external=0):
    """Compile actual local outcome function on distinct value fibers.
    If inverse supplied, it MUST enumerate all value tuples with reward
    not equal to the explicit exact default; forward replay verifies
    each, missing complement correctness is a trusted complete semantic
    inverse contract. Without inverse, direct distinct VALUE product
    complete, not PROGRAM tuples. Invalid local candidate represented
    by reward=None, only safe where actual program semantics invalid.
    """
    S=tuple(scope)
    if len(set(S))!=len(S)or any(not 0<=j<D.n for j in S):raise ValueError('actual hole scope')
    B=tuple(F0.get(j,context)for j in S);M=tuple(dict(a)for a in B);values=tuple(tuple(x)for x in M);A=[];seen=set();default=interval(default)
    if inverse is not None and default is None:raise ValueError('sparse inverse requires exact complement')
    It=product(*values)if inverse is None else inverse(values)
    for z in It:
        v=tuple(z)
        if len(v)!=len(S)or any(x not in a for x,a in zip(v,M)):raise ValueError('actual finite inverse value tuple')
        if inverse is not None:
            if v in seen:continue
            seen.add(v)
        W.charge(1,external+F0.ret+sum(map(len,B))+len(seen)+len(A)*(len(S)+3),'residual_local_semantic_factors')
        q=interval(reward(outcome(v)))
        if q is None:
            if default is not None:raise ValueError('exact default cannot hide invalid local program')
            continue
        if default is not None and q==default:continue
        A.append(Row(tuple(a[x]for x,a in zip(v,M)),*q))
    return Factor(S,tuple(A),default)

class FactorBank:
    """Optional exact duplicate factor aggregation, no source order
    assumptions. Factor intervals add by multiplicity, actual complete
    fixed old trace only. All prep charged; partial omitted factors NOT
    claimed complete or used to certify actual raw.
    """
    def __init__(self,W,external=0,record_cap=None):self.W=W;self.ext=external;self.cap=record_cap;self.D={};self.records=0;self.count=0
    def add(self,f):
        k=f.key();q=self.D.get(k)
        if q is None:
            if self.cap is not None and self.records+f.records>self.cap:raise Refused('residual factor bank records')
            self.W.charge(0,self.ext+self.records+f.records,'residual_factor_bank');self.D[k]=[f,f.n];self.records+=f.records
        else:q[1]+=f.n
        self.count+=f.n
    def factors(self):
        A=[]
        for f,n in self.D.values():
            z=copy(f);z.n=n;A.append(z) # share actual immutable rows/projections
        return tuple(A)


def compile_panel(panel,sites,skeleton,D,terms,primitives,provider,W,*,cache_records=0,factor_records=None,external=0):
    """Actual joint multi-root skeleton on causal site.context, suitable
    for pure structural proposal of multiple operations. All holes tied
    across all sites; reward uses actual local composite outcome, not
    sum of independent root gains. Caller apply_outcome maps tuple of
    emitted roots to actual proper one-use effect. New global state
    trajectory still requires independent exact full all-use replay.
    """
    if len(skeleton.holes)!=D.n or any(any(t.sort!=skeleton.holes[i]for t in A)for i,A in enumerate(D.D)):raise ValueError('actual skeleton/closed typed term domain')
    F0=Fibers(D,lambda j,t,c:terms.value(t,c),W,cache_records,external);B=FactorBank(W,external,factor_records)
    try:
        for site in sites:
            f=compile_factor(D,F0,range(D.n),site.context,lambda v:skeleton.run(v,primitives,provider,site.context),lambda v:panel.reward(site,v),W,external=external+B.records)
            B.add(f)
    except (Refused,MemoryError,RecursionError)as e:return B,F0,False,'resource partial source factor panel: '+(str(e)or type(e).__name__)
    return B,F0,True,'complete declared old-trajectory factor panel'

@dataclass(frozen=True)
class Result:
    cp:object
    assignment:object
    lower:int
    upper:object
    raw:object
    complete:bool
    nodes:int
    evaluated:int
    status:str


def solve(D,factors,old_cp,encode,fee_lower,bits,W,incumbent=0,cp_cap=None,external=0):
    """Exact finite WITNESS-PROPOSAL surrogate optimization with actual
    physical code (encode actual full CP; fee_lower absolute bytes valid
    for every completion of decoded choice box). Shared code/refs can be
    nonadditive: caller actual safe lower, no guessed sum of costs.
    Incremental fiber-projection B&B updates only factors incident to
    split hole; reuse exact value-semantic rectangles. Complete means
    declared finite surrogate, NOT arbitrary raw dynamic optimum.
    """
    if type(old_cp)is not bytes or type(incumbent)is not int or type(bits)is not int or bits<0 or cp_cap is not None and cp_cap<len(old_cp):raise ValueError('actual CP/cap/directed surrogate score')
    F0=tuple(factors);S=1<<bits;B=list(D.full);Z=[f.full for f in F0];U=[];by=[[]for _ in range(D.n)];fixed=external+sum(f.records for f in F0)+sum(len(a)for a in D.D);best=incumbent;win=None;assignment=None;rawbest=None;up=incumbent;nodes=0;evals=0;globalU=None;complete=True;status='complete finite directed surrogate enclosure; actual raw replay required'
    for k,f in enumerate(F0):
        if any(not 0<=j<D.n for j in f.scope):raise ValueError('actual factor hole ID')
        for j in f.scope:by[j].append(k)
    def fee():
        W.charge(sum(m.bit_count()for m in B),fixed,'residual_actual_price_box');n=fee_lower(D.decoded(tuple(B)))
        if type(n)is not int or n<0:raise ValueError('actual physical absolute lower bytes')
        return n,8*S*(n-len(old_cp))
    def test():
        nonlocal best,win,assignment,rawbest,up,evals
        A=D.assignment(B);cp=encode(A);evals+=1
        if cp is None:return
        if type(cp)is not bytes:raise ValueError('actual complete candidate CP')
        if cp_cap is not None and len(cp)>cp_cap:return
        n,c=fee()
        if n>len(cp):raise AssertionError('unsafe actual physical fee lower')
        lo=hi=0
        for f,z in zip(F0,Z):
            q=f.exact(z,B,W,fixed)
            if q is None:return
            lo+=q[0];hi+=q[1]
        f=8*S*(len(cp)-len(old_cp));up=max(up,hi-f)
        if lo-f>best:best=lo-f;win=cp;assignment=A;rawbest=(lo,hi)
    def choose():
        J=[j for j,m in enumerate(B)if m&(m-1)]
        if not J:return None,None
        # Actual remaining factor score range determines priority.
        j=max(J,key=lambda j:(sum(U[k]-F0[k].n*F0[k].minlo for k in by[j]if F0[k].minlo is not None),B[j].bit_count(),-j));m=B[j]
        # Split semantic value fiber from highest remaining optimistic
        # reward tier when it genuinely separates current choices.
        for k in sorted(by[j],key=lambda k:-U[k]):
            f=F0[k];Q=Z[k];pos=f.scope.index(j)
            for h,r in f.tiers:
                q=Q&r
                if not q:continue
                for i in bits(q):
                    W.charge(1,fixed,'residual_semantic_split');a=f.R[i].masks[pos]&m
                    if a and a!=m:return j,a
        # If score fibers identical, physical code may still differ.
        a=0
        for i in list(bits(m))[:m.bit_count()//2]:a|=1<<i
        return j,a
    def visit(total,depth_records=0):
        nonlocal nodes,up
        nodes+=1;W.charge(1,fixed+depth_records,'residual_inverse_joint_node');n,f=fee();v=total-f
        if cp_cap is not None and n>cp_cap or v<=best:return
        j,a=choose()
        if j is None:test();return
        old=B[j];children=[]
        for m in (a,old^a):
            B[j]=m;R=[];t=total;valid=True
            for k in by[j]:
                p=F0[k];z=p.restrict(Z[k],j,m,W,fixed+depth_records+len(R));u=p.upper(z,B,W,fixed+depth_records+len(R))
                if u is None:valid=False;break
                t+=u-U[k];R.append((k,z,u,Z[k],U[k]))
            if valid:
                b,c=fee();v=t-c
                if (cp_cap is None or b<=cp_cap)and v>best:children.append((v,m,t,R))
        B[j]=old
        nrec=sum(len(q[3])*5+3 for q in children);W.charge(0,fixed+depth_records+nrec,'residual_child_patches')
        for v,m,t,R in sorted(children,key=lambda x:-x[0]):
            if v<=best:continue
            B[j]=m
            for k,z,u,x,y in R:Z[k]=z;U[k]=u
            try:visit(t,depth_records+nrec)
            finally:
                for k,z,u,x,y in R:Z[k]=x;U[k]=y
                B[j]=old
    try:
        W.charge(0,fixed+3*len(F0)+len(B),'residual_joint_preflight')
        for f,z in zip(F0,Z):
            q=f.upper(z,B,W,fixed)
            if q is None:return Result(None,None,best,best,None,True,0,0,'no valid finite surrogate assignment')
            U.append(q)
        total=sum(U);_,fee0=fee();globalU=max(best,total-fee0)
        visit(total)
    except (Refused,MemoryError,RecursionError)as e:complete=False;status='resource partial surrogate: '+(str(e)or type(e).__name__)
    upper=max(up,best)if complete else None if globalU is None else max(globalU,up,best)
    return Result(win,assignment,best,upper,rawbest,complete,nodes,evals,status)
