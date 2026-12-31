"""Exact pullback of observed native output events to one shared raw latent.
A factor is a nonnegative rational weighted SERIES, not a probability
distribution over all possible latent strings. Multiply with prior before
completion normalization. Supports independently reversed reads, arbitrary
padding, strict prefix or whole-output observation, early EOS.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque
from functools import lru_cache
import time
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C
import pretrain_native_independent_composition_20261231 as M

EPS=-1
ALPH=N.ABC[:-1]

@dataclass(frozen=True)
class Potential:
    W:C.WA
    reverse:bool
    def value(self,raw):return self.W.whole(raw[::-1] if self.reverse else raw)
    def orient(self,reverse):return self.W if self.reverse==reverse else self.W.reverse()

def observer(r,kind,reverse):
    """Finite Boolean DFA on ORIENTED complete output string.
    Prefix raw event for reversed output is suffix rev(r) in this order.
    """
    assert kind in ('whole','prefix') and all(y in ALPH for y in r)
    z=r[::-1] if reverse else r;m=len(z)
    if kind=='prefix' and reverse:
        n=m+1;D=[]
        for k in range(n):
            row={}
            for y in ALPH:
                w=z[:k]+bytes([y])
                row[y]=max(j for j in range(m+1) if w.endswith(z[:j]))
            D.append(row)
    else:
        n=m+2;fail=m+1;D=[]
        for k in range(n):
            row={}
            for y in ALPH:
                if k<m and y==z[k]:j=k+1
                elif k==m and kind=='prefix':j=m
                else:j=fail
                row[y]=j
            D.append(row)
    return tuple(D),frozenset((m,))

def fixed_alignment(known,slot,latent_pre,known_pre):
    """Unique aligned columns for each input string; label consumes a
    variable operand byte, EPS consumes only a known byte with latent PAD.
    """
    L=len(known);pad=N.PAD
    pair=lambda a,b:N.AI[a]*N.N+N.AI[b]
    col=lambda a,b:pair(a,b) if slot==0 else pair(b,a)
    ini=(('sb0' if latent_pre else 'sa',0),('lb0' if known_pre else 'la',0))
    def expand(s):
        phase,t=s;R=[];f=False
        def actual(k,dst):return [(a,col(a,k),dst) for a in ALPH]
        if phase=='sa':
            if t==L:f=True
            else:
                R.extend(actual(known[t],('sa',t+1)))
                R.append((EPS,col(pad,known[t]),('sf',t+1)))
        elif phase=='sf':
            if t==L:f=True
            else:R.append((EPS,col(pad,known[t]),('sf',t+1)))
        elif phase=='sb0':
            if t==L:f=True
            else:
                R.extend(actual(known[t],('sb1',t+1)))
                R.append((EPS,col(pad,known[t]),('sb0',t+1)))
        elif phase=='sb1':
            if t==L:f=True
            else:R.extend(actual(known[t],('sb1',t+1)))
        elif phase=='la':
            f=t==L+1;k=known[t] if t<L else pad
            R.extend(actual(k,('la',min(t+1,L+1))))
        elif phase=='lb0':R.extend(actual(pad,('lbpad',0)))
        elif phase=='lbpad':
            R.extend(actual(pad,('lbpad',0)))
            if L==0:f=True
            else:R.extend(actual(known[0],('lbknow',1)))
        elif phase=='lbknow':
            if t==L:f=True
            else:R.extend(actual(known[t],('lbknow',t+1)))
        else:raise ValueError(phase)
        return R,f
    return ini,expand

def tail_success(consumer,D,accept,max_scc=None):
    # On PADPAD forever, probability of ever terminating with DFA accept.
    n=len(D);K=len(consumer.cells);A=[];b=[]
    for s in range(K):
        d,p=consumer.cell(s,N.PP)
        for q,R in enumerate(D):
            row=defaultdict(F)
            for y in ALPH:row[d*n+R[y]]+=p[N.AI[y]]
            A.append(dict(row));b.append(p[N.AI[N.EOS]] if q in accept else F(0))
    h,diag=C.graph_solve(A,b,max_scc)
    assert all(0<=z<=1 for z in h)
    return lambda s,q:h[s*n+q],diag

def remove_epsilon(W):
    """Exact epsilon closure for DAG of epsilon arcs. No stochastic mass
    assumptions on this factor (can have infinite total over all strings).
    E* M_x per label, E* f terminal, unchanged initial.
    """
    n=W.n;out=[];ind=[0]*n
    for R in W.edges:
        x=[(j,w) for a,j,w in R if a==EPS];out.append(x)
        for j,w in x:ind[j]+=1
    Q=deque(i for i,z in enumerate(ind) if z==0);order=[]
    while Q:
        i=Q.popleft();order.append(i)
        for j,w in out[i]:
            ind[j]-=1
            if ind[j]==0:Q.append(j)
    assert len(order)==n # known-only columns strictly advance finite t
    S=[None]*n;count=0
    for i in reversed(order):
        v=defaultdict(F);v[i]=F(1)
        for j,w in out[i]:
            for k,u in S[j].items():v[k]+=w*u
        S[i]=dict(v);count+=len(v)
    E=[];f=[]
    for i,v in enumerate(S):
        row=defaultdict(F);z=F(0)
        for j,w in v.items():
            z+=w*W.final[j]
            for a,k,u in W.edges[j]:
                if a!=EPS:row[a,k]+=w*u
        E.append(tuple((a,k,u) for (a,k),u in sorted(row.items()) if u));f.append(z)
    return C.WA(W.alpha,tuple(E),tuple(f)).trim(),dict(epsilon_edges=sum(map(len,out)),closure_records=count)

def compile_observation(consumer,fixed,slot,r,kind,*,max_states=None,max_scc=None):
    """Return F(raw)=P(complete output=raw event | latent raw, fixed) or
    P(raw output starts r | latent raw, fixed), without conditioning on
    observed target length. External marker excluded from r.
    """
    assert slot in (0,1) and all(y in ALPH for y in fixed)
    t=time.perf_counter();o=consumer.orientation
    rev=bool(o&(1 if slot==0 else 2));known_rev=bool(o&(2 if slot==0 else 1))
    known=fixed[::-1] if known_rev else fixed
    lp=bool(o&(8 if slot==0 else 16));kp=bool(o&(16 if slot==0 else 8))
    D,accept=observer(r,kind,bool(o&4));tail,td=tail_success(consumer,D,accept,max_scc)
    ini,step=fixed_alignment(known,slot,lp,kp)
    # Factor initially duplicates disjoint length-order possibilities.
    # EOS success may occur before end of aligned input; retain done
    # state with weight1 while consuming the rest of the alignment.
    @lru_cache(None)
    def events(s,q,u):
        d,p=consumer.cell(s,u);E=defaultdict(F)
        for y in ALPH:E[d,D[q][y]]+=p[N.AI[y]]
        if q in accept:E[-1,-1]+=p[N.AI[N.EOS]]
        return tuple((s1,q1,w) for (s1,q1),w in E.items() if w)
    def expand(state):
        a,s,q=state;arcs,end=step(a);R=[]
        if s==-1:
            R=[(x,(b,-1,-1),F(1)) for x,u,b in arcs]
            f=F(1) if end else F(0)
        else:
            for x,u,b in arcs:
                R.extend((x,(b,s1,q1),w) for s1,q1,w in events(s,q,u))
            f=tail(s,q) if end else F(0)
        return R,f
    V=C.build([((a,0,0),F(1)) for a in ini],expand,max_states)
    W,ed=remove_epsilon(V)
    return Potential(W,rev),dict(pre=V.stats(),post=W.stats(),observer_states=len(D),tail=td,
        epsilon=ed,cell_observer_cache=events.cache_info().currsize,build_s=time.perf_counter()-t)

def label_index(W):
    D=[]
    for R in W.edges:
        z=defaultdict(list)
        for a,j,w in R:z[a].append((j,w))
        D.append(dict(z))
    return D

def hadamard(A,B,max_states=None):
    """Pointwise weighted string product; shared input draw retained.
    No summing separate marginal likelihoods, no independent prior copies.
    """
    X=label_index(A);Y=label_index(B)
    def expand(s):
        i,j=s;R=[]
        for a,L in X[i].items():
            if a in Y[j]:
                R.extend((a,(k,l),u*v) for k,u in L for l,v in Y[j][a])
        return R,A.final[i]*B.final[j]
    ini=[((i,j),u*v) for i,u in enumerate(A.alpha) if u for j,v in enumerate(B.alpha) if v]
    return C.build(ini,expand,max_states).trim()

def bound_records(A,B):
    # Upper proxy for one pair-product's generated initial, state and
    # matched-label arc records. Not a physical wall/bytes prediction.
    ca=defaultdict(int);cb=defaultdict(int)
    for R in A.edges:
        for a,j,w in R:ca[a]+=1
    for R in B.edges:
        for a,j,w in R:cb[a]+=1
    return A.n*B.n+sum(c*cb[a] for a,c in ca.items())+sum(bool(x) for x in A.alpha)*sum(bool(x) for x in B.alpha)

@dataclass(frozen=True)
class Posterior:
    joint:M.Operand # locally normalized, initial sum is actual evidence
    evidence:F
    def conditional(self):
        assert self.evidence>0
        W=self.joint.W
        return M.Operand(C.WA(tuple(a/self.evidence for a in W.alpha),W.edges,W.final),self.joint.reverse)
    def joint_value(self,raw):
        return self.joint.W.whole(raw[::-1] if self.joint.reverse else raw)

def posterior(prior,factors,*,max_states=None,max_scc=None):
    """Joint evidence/posterior of shared latent x and conditionally
    independent observed events, each factor <=1. Factor orientations
    adapt to prior. Evaluate smallest current record proxy first.
    """
    t=time.perf_counter();W=prior.W.trim();pending=[(i,f.orient(prior.reverse).trim()) for i,f in enumerate(factors)]
    initial=W.stats();trace=[]
    while pending:
        k=min(range(len(pending)),key=lambda j:(bound_records(W,pending[j][1]),pending[j][0]))
        i,V=pending.pop(k);ub=bound_records(W,V);old=W.stats()
        W=hadamard(W,V,max_states)
        trace.append(dict(factor=i,before=old,factor_size=V.stats(),record_bound=ub,after=W.stats()))
    U,sd=W.normalize(max_scc);m=sum(U.alpha)
    # Caller supplies valid finite-mass prior and likelihood factors
    # with pointwise value <=1. This invariant does not independently
    # validate arbitrary caller-provided series.
    assert 0<=m<=1
    return Posterior(M.Operand(U,prior.reverse),m),dict(prior=initial,products=trace,
        joint=U.stats(),normalization=sd,evidence=str(m),build_s=time.perf_counter()-t)
