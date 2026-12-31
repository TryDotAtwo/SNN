"""Finite proper weighted output programs with shared fresh lexical binders.
A label sampled once, every repeated Ref emits the same raw spelling. Full
observer monoid effect integrates all spelling lengths/alignments.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from heapq import heappush,heappop
from math import factorial,prod
from time import perf_counter
import pretrain_native_fresh_lexical_20261231 as L

@dataclass(frozen=True)
class Edge:
    dst:int
    weight:F
    emit:tuple # int binder id or bytes literal

@dataclass(frozen=True)
class Program:
    types:tuple # one source prior type per labeled fresh binder
    rows:tuple
    final:tuple
    def __post_init__(self):
        n=len(self.rows);m=len(self.types)
        if n<1 or len(self.final)!=n or any(not isinstance(t,int) or t<0 for t in self.types):raise ValueError('program shape')
        for i,R in enumerate(self.rows):
            if not isinstance(self.final[i],F) or self.final[i]<0:raise ValueError('final')
            z=self.final[i]
            for e in R:
                if not isinstance(e,Edge) or not isinstance(e.dst,int) or not i<e.dst<n or not isinstance(e.weight,F) or e.weight<0:raise ValueError('edge')
                if any(not isinstance(x,bytes) and (not isinstance(x,int) or not 0<=x<m) for x in e.emit):raise ValueError('emission ref')
                z+=e.weight
            if z!=1:raise ValueError('non-normalized output program')
    def bounds(self,n):
        c=Counter(self.types)
        if any(not 0<=t<n for t in c):raise ValueError('source type')
        return tuple(c[t] for t in range(n))

def literal_program(types,emits):
    return Program(tuple(types),((Edge(1,F(1),tuple(emits)),),()),(F(0),F(1)))

def output(B,P,max_records=None,max_work=None,normalize=True):
    """Exact output observer mass over all latent program branches/aliases.
    At first Ref choose a color abstractly (weight1), retain until last
    possible future use; total type/color counts survive. Terminal weight
    B.completion integrates all concrete names and unused binder slots.
    No unobserved lexical value enters program row choice (explicit contract).
    Limits cap retained DP records/transition attempts, not temporary construction, actual bytes/time.
    """
    if P.bounds(len(B.bounds))!=B.bounds:raise ValueError('binder count/prior mismatch')
    if normalize and not B.Z:raise ValueError('no feasible fresh-name allocation')
    n=len(P.rows);k=len(B.bounds);C=len(B.colors);Fut=[0]*n
    for v in range(n-1,-1,-1):
        u=0
        for e in P.rows[v]:
            u|=Fut[e.dst]
            for x in e.emit:
                if isinstance(x,int):u|=1<<x
        Fut[v]=u
    A=[defaultdict(F) for _ in range(n)];A[0][B.obs.start,(),(0,)*(k*C)]=F(1)
    O=defaultdict(F);work=0;visits=0;peak=1;pending=1;maxedge=1;literal={}
    def check(n):
        if max_records is not None and n>max_records:raise L.Limit('program DP record budget')
    def charge():
        nonlocal work
        if max_work is not None and work>=max_work:raise L.Limit('program DP transition budget')
        work+=1
    for v in range(n):
        R=A[v];pending-=len(R);visits+=len(R)
        if P.final[v]:
            for (d,M,c),w in R.items():
                charge();z=B.completion(c)
                if z:O[d]+=w*P.final[v]*z
        for e in P.rows[v]:
            if not e.weight:continue
            Q=dict(R)
            for x in e.emit:
                N=defaultdict(F)
                if isinstance(x,bytes):
                    if x not in literal:literal[x]=B.obs.effect(x)
                    for (d,M,c),w in Q.items():
                        charge();N[B.obs.apply(literal[x],d),M,c]+=w
                else:
                    t=P.types[x]
                    for (d,M,c),w in Q.items():
                        a=dict(M)
                        if x in a:
                            charge();N[B.obs.apply(B.colors[a[x]],d),M,c]+=w
                        else:
                            # A retired label cannot recur: structural future
                            # occurrence set monotonically shrinks along DAG.
                            for i,col in enumerate(B.colors):
                                charge();j=i*k+t;b=c[:j]+(c[j]+1,)+c[j+1:]
                                local=b[i*k:(i+1)*k]
                                if not B.E[col].get(local,F(0)):continue
                                u=tuple(sorted(M+((x,i),)))
                                N[B.obs.apply(col,d),u,b]+=w
                Q=dict(N);check(pending+len(Q));maxedge=max(maxedge,len(Q))
                if not Q:break
            D=A[e.dst];f=Fut[e.dst]
            for (d,M,c),w in Q.items():
                charge();z=d,tuple((x,i) for x,i in M if f>>x&1),c
                if z not in D:pending+=1
                D[z]+=w*e.weight
            check(pending);peak=max(peak,pending)
        A[v].clear()
    if sum(O.values(),F(0))!=B.Z:raise AssertionError('program mass conservation')
    out={s:v/B.Z for s,v in O.items()} if normalize else dict(O)
    return out,dict(visits=visits,work=work,peak_pending_records=peak,peak_edge_records=maxedge,completion_records=len(B.completion_cache))

def next_law(B,P,**limits):
    if not isinstance(B.obs,L.PrefixObserver):raise ValueError('next observer')
    O,S=output(B,P,**limits);obs=B.obs;stop=O.get(obs.end,F(0));n=[O.get(obs.base+a,F(0)) for a in range(256)]
    z=stop+sum(n,F(0))
    if not z:return dict(prefix_probability=F(0),conditional=None,stats=S)
    return dict(prefix_probability=z,conditional=(stop/z,tuple(x/z for x in n)),stats=S)

class KnownBank(L.Bank):
    """Exact coefficient table on a finite enumerated subset of lexemes."""
    def __init__(self,sources,bounds,obs,forbidden,E):
        self.sources=tuple(sources);self.bounds=tuple(bounds);self.obs=obs;self.forbidden=frozenset(forbidden)
        self.moments={};self.stats={};self.reused=0;self.set_coefficients(E)

class Enumerator:
    """Positive lexical prefix enumeration. Highest total unresolved source
    prefix mass first; never discard unknown tails as impossible. Conditional
    all-different mass bound, no signed moment cancellation.
    """
    def __init__(self,sources,bounds,obs,forbidden=()):
        self.sources=tuple(sources);self.bounds=tuple(bounds);self.obs=obs;self.forbidden=frozenset(bytes(w) for w in forbidden)
        if len(self.sources)!=len(self.bounds) or any(not isinstance(x,int) or x<0 for x in self.bounds):raise ValueError('bounds')
        self.zero=(0,)*len(self.bounds);self.rem=[1-sum((S.word(w) for w in self.forbidden),F(0)) for S in self.sources]
        if any(x<0 for x in self.rem):raise ValueError('anchor mass')
        self.heap=[];self.E={};self.expanded=0;self.words=0;self.peak=0
        self.active=tuple(i for i,x in enumerate(self.bounds) if x)
        if self.active:
            V=tuple(S.initial() if i in self.active else {} for i,S in enumerate(self.sources))
            self._push(b'',V)
    def _push(self,w,V):
        p=sum((sum(v.values(),F(0)) for v in V),F(0))
        if p:heappush(self.heap,(-p,w,V));self.peak=max(self.peak,len(self.heap))
    def advance(self,prefixes):
        if not isinstance(prefixes,int) or prefixes<0:raise ValueError('prefix budget')
        ran=0
        while self.heap and ran<prefixes:
            _,w,V=heappop(self.heap);ran+=1;self.expanded+=1
            q=tuple(sum((x*S.stop[i] for i,x in v.items()),F(0)) for S,v in zip(self.sources,V))
            if w not in self.forbidden and any(q):
                c=self.obs.effect(w);old=self.E.get(c,{self.zero:F(1)});N=defaultdict(F,old)
                for n,p in old.items():
                    for t,z in enumerate(q):
                        if z and n[t]<self.bounds[t]:
                            u=n[:t]+(n[t]+1,)+n[t+1:];N[u]+=p*z
                self.E[c]=dict(N);self.words+=1
                for t,z in enumerate(q):
                    self.rem[t]-=z
                    if self.rem[t]<0:raise AssertionError('negative remaining mass')
            alphabet=set()
            for S,v in zip(self.sources,V):
                for i,x in v.items():alphabet.update(S.table[i])
            for a in sorted(alphabet):
                U=tuple(S.step(v,a) for S,v in zip(self.sources,V));self._push(w+bytes([a]),U)
        if not self.heap and any(self.rem[t] for t in self.active):raise AssertionError('missing lexical mass')
        return ran
    def bound(self,P,**limits):
        """Probability enclosures using known-all names and residual mass.
        No assumption all unseen names available/distinct; upper ignores all
        collisions among residual names and against known set.
        """
        B=KnownBank(self.sources,self.bounds,self.obs,self.forbidden,self.E)
        U={a:prod((self.rem[t]**k/F(factorial(k)) for t,k in enumerate(a) if k),start=F(1)) for a in L.indices(self.bounds)}
        hi=L.fp(self.bounds)*L.poly_mul(B.total,U,self.bounds).get(self.bounds,F(0))
        if hi<B.Z:raise AssertionError('normalizer bound')
        unknown=hi-B.Z;O,S=output(B,P,normalize=False,**limits)
        out=dict(feasibility='positive' if B.Z else 'impossible' if not hi else 'unresolved',normalizer=(B.Z,hi),unknown_upper=unknown,known=O,stats=S,
                 expanded_prefixes=self.expanded,known_words=self.words,peak_prefix_records=self.peak,remaining=tuple(self.rem))
        if hi:
            out['event_bounds']={s:(O.get(s,F(0))/hi,(O.get(s,F(0))+unknown)/hi) for s in range(self.obs.n)}
        else:out['event_bounds']=None
        if isinstance(self.obs,L.PrefixObserver):
            A=self.obs;R=O.get(A.end,F(0))+sum((O.get(A.base+a,F(0)) for a in range(256)),F(0));d=R+unknown
            out['known_prefix_mass']=R;out['prefix_conditional_if_positive']=None
            if d:
                def interval(s):
                    x=O.get(s,F(0));return x/d,(x+unknown)/d
                out['prefix_conditional_if_positive']=(interval(A.end),tuple(interval(A.base+a) for a in range(256)))
        return out

def solve_next(sources,P,prefix,forbidden=(),moment_limits=None,program_limits=None,enumeration_prefix_budget=None,previous=None):
    """Public exact-or-bounded call. Caller supplies admissible resource
    proxies, no invented distribution of backend costs. Exact moment
    backend first subject to actual caps; failed work charged, fallback
    lexical enumeration if explicitly admitted. No claim globally optimal.
    """
    obs,_,_,_=L.next_observer(prefix);bounds=P.bounds(len(sources));t=perf_counter();program_limits=program_limits or {}
    failure=None
    try:
        B=L.Bank(sources,bounds,obs,forbidden,moment_limits,previous)
        if not B.Z:return dict(status='unavailable',reason='zero distinct normalizer',seconds=perf_counter()-t)
        r=next_law(B,P,**program_limits)
        return dict(status='exact',law=r,bank=B,seconds=perf_counter()-t)
    except L.Limit as e:failure=str(e)
    elapsed=perf_counter()-t
    if enumeration_prefix_budget is None:return dict(status='unresolved',reason=failure,seconds=elapsed)
    E=Enumerator(sources,bounds,obs,forbidden);E.advance(enumeration_prefix_budget)
    try:r=E.bound(P,**program_limits)
    except L.Limit as e:return dict(status='unresolved',reason=failure,fallback_reason=str(e),prefix_enumerator=E,seconds=perf_counter()-t)
    if r['normalizer'][1]==0:return dict(status='unavailable',reason='zero distinct normalizer',exact_attempt_seconds=elapsed,bound=r,seconds=perf_counter()-t)
    if r['normalizer'][0]==r['normalizer'][1]:
        z=r['known_prefix_mass'];A=obs;O=r['known'];law=dict(prefix_probability=z/r['normalizer'][0],conditional=None if not z else (O.get(A.end,F(0))/z,tuple(O.get(A.base+b,F(0))/z for b in range(256))))
        return dict(status='exact_enumerated',law=law,exact_attempt_seconds=elapsed,bound=r,seconds=perf_counter()-t)
    return dict(status='bounded',reason=failure,exact_attempt_seconds=elapsed,bound=r,prefix_enumerator=E,seconds=perf_counter()-t)
